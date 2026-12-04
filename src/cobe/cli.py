"""Command-line interface: ``cobe plan | run | ls | show``."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.markup import escape
from rich.table import Table

from cobe.config.loader import (
    ConfigError,
    config_hash,
    dump_config,
    load_config,
)
from cobe.eval.metrics import MatrixMetrics, format_value
from cobe.experiment import ExperimentConfig
from cobe.runner.cache import Cache
from cobe.runner.local import LocalExecutor, StageFailedError
from cobe.runner.plan import Plan, PlanError, compile_experiment
from cobe.runner.plugins import load_plugins, plugin_list
from cobe.runner.results import CONFIG_FILE, RunDir, list_runs, run_metrics
from cobe.runner.stage import Stage, topological
from cobe.runner.status import required_keys
from cobe.train.resume import EXIT_STOPPED

app = typer.Typer(
    name="cobe",
    help="Continual learning of multimodal LLMs across model upgrades.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
console = Console()
logger = logging.getLogger("cobe")


@dataclass
class Settings:
    """Options shared by every command."""

    cache: Cache
    results: Path
    plugins: list[str] = field(default_factory=list)


def _settings(ctx: typer.Context) -> Settings:
    settings = ctx.obj
    if not isinstance(settings, Settings):
        msg = "missing settings"
        raise TypeError(msg)
    return settings


def _fail(message: str) -> typer.Exit:
    console.print(f"[red]error:[/red] {escape(message)}")
    return typer.Exit(code=1)


@app.callback()
def main(
    ctx: typer.Context,
    cache_dir: Annotated[Path, typer.Option("--cache-dir", envvar="COBE_CACHE", help="Stage cache root.")] = Path(
        "cache"
    ),
    results_dir: Annotated[Path, typer.Option("--results-dir", envvar="COBE_RESULTS", help="Results root.")] = Path(
        "results"
    ),
    plugin: Annotated[
        list[str] | None, typer.Option("--plugin", "-p", help="Extra module or .py file registering components.")
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
) -> None:
    """Continual learning of multimodal LLMs across model upgrades."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=Console(stderr=True), show_path=False)],
        force=True,
    )
    plugins = plugin_list(plugin or [])
    load_plugins(plugins)
    ctx.obj = Settings(cache=Cache(cache_dir), results=results_dir.expanduser().resolve(), plugins=plugins)


def _compile(cfg: ExperimentConfig) -> Plan:
    try:
        return compile_experiment(cfg)
    except PlanError as exc:
        raise _fail(str(exc)) from None


def _load(path: Path, overrides: list[str] | None) -> ExperimentConfig:
    try:
        return load_config(path, overrides or [])
    except ConfigError as exc:
        raise _fail(str(exc)) from None


def _stage_status(cache: Cache, stage: Stage, needed: set[str]) -> str:
    if stage.is_external:
        return "external" if cache.is_done(stage) else "[red]external missing[/red]"
    if cache.is_done(stage):
        return "[green]cached[/green]"
    if stage.key not in needed:
        return "[dim]not needed[/dim]"
    if cache.partial_dir(stage).exists():
        return "[yellow]partial[/yellow]"
    return "missing"


def _print_plan(plan: Plan, cache: Cache, stages: list[Stage], *, subset: bool = False) -> None:
    needed = required_keys(stages if subset else plan.targets(), cache)
    table = Table(title=f"{plan.name}: {len(stages)} stages", show_lines=False)
    for column in ("#", "label", "kind", "key", "gpus", "status"):
        table.add_column(column, overflow="fold")
    for index, stage in enumerate(stages):
        resources = plan.resources_for(stage)
        table.add_row(
            str(index),
            escape(plan.label(stage)),
            stage.kind,
            stage.key,
            str(resources.gpus),
            _stage_status(cache, stage, needed),
        )
    console.print(table)
    done = sum(cache.is_done(s) for s in stages)
    to_run = sum(s.key in needed for s in stages)
    skipped = len(stages) - done - to_run
    console.print(
        f"{done} of {len(stages)} stages done; {to_run} to run"
        + (f"; {skipped} not needed (only read by finished stages)." if skipped else ".")
    )


def _execute(
    settings: Settings,
    plan: Plan,
    run_dir: RunDir,
    stages: list[Stage],
    *,
    dry_run: bool,
    in_process: bool,
    keep_going: bool,
    limits: TimeLimits | None = None,
) -> None:
    cache = settings.cache
    limits = limits or TimeLimits()
    if dry_run:
        _print_plan(plan, cache, stages, subset=True)
        run_dir.update(status="dry-run")
        return
    run_dir.update(status="running")
    local = LocalExecutor(
        cache,
        run_dir,
        in_process=in_process,
        plugins=settings.plugins,
        keep_going=keep_going,
        time_limit_minutes=limits.time_limit_minutes,
        checkpoint_minutes=limits.checkpoint_minutes,
        stop_margin_minutes=limits.stop_margin_minutes,
    )
    try:
        report = local.run(plan, stages)
    except StageFailedError as exc:
        run_dir.update(status="failed")
        raise _fail(str(exc)) from None
    if report.stopped:
        run_dir.update(status="stopped")
        console.print(
            f"stopped before the time limit in {', '.join(report.stopped)} ({len(report.executed)} stages ran, "
            f"{len(report.cached)} cached); checkpoints kept: cobe run --resume {run_dir.path} continues it"
        )
        raise typer.Exit(code=EXIT_STOPPED)
    complete = all(cache.is_done(s) for s in stages)
    run_dir.update(status="done" if complete else "incomplete")
    console.print(
        f"ran {len(report.executed)} stages, {len(report.cached)} cached"
        + (f", {len(report.not_needed)} not needed" if report.not_needed else "")
        + (f", {len(report.failed)} failed, {len(report.skipped)} skipped" if report.failed else "")
    )
    console.print(f"run directory: {run_dir.path}")
    if not complete:
        raise typer.Exit(code=1)
    return


@dataclass(frozen=True)
class TimeLimits:
    """The local executor's time limit and its checkpoint / stop settings (``LocalExecutor``'s options)."""

    time_limit_minutes: float | None = None
    checkpoint_minutes: float = 10.0
    stop_margin_minutes: float = 4.0


def _new_run(settings: Settings, cfg: ExperimentConfig, plan: Plan, executor: str) -> RunDir:
    digest = config_hash(cfg)
    run_dir = RunDir.create(settings.results, cfg.name, digest)
    run_dir.init(
        name=cfg.name,
        kind="experiment",
        tags=cfg.tags,
        config_hash=digest,
        config_yaml=dump_config(cfg),
        cache=settings.cache,
        executor=executor,
    )
    run_dir.write_plan(plan, settings.cache)
    return run_dir


DryRunOpt = Annotated[bool, typer.Option("--dry-run", help="List the stages without running.")]
InProcessOpt = Annotated[bool, typer.Option("--in-process", help="Local: run stages in this process.")]
KeepGoingOpt = Annotated[bool, typer.Option("--keep-going", help="Local: continue after a failed stage.")]
OverridesArg = Annotated[list[str] | None, typer.Argument(help="Overrides key.sub=value.")]
TimeLimitOpt = Annotated[
    float | None,
    typer.Option(
        "--time-limit",
        min=0,
        help="Local: minutes this run may take; stages checkpoint and stop cleanly before it (exit 75), and running "
        "again continues them.",
    ),
]
CheckpointOpt = Annotated[
    float,
    typer.Option(
        "--checkpoint-minutes", min=0.1, help="Local, with --time-limit: minutes between training checkpoints."
    ),
]
StopMarginOpt = Annotated[
    float,
    typer.Option(
        "--stop-margin",
        min=0,
        help="Local, with --time-limit: stages stop this many minutes before the limit (last step and checkpoint).",
    ),
]
TargetOpt = Annotated[
    list[str] | None,
    typer.Option("--target", "-t", help="Only what these stages need (label or key, repeatable), e.g. metrics."),
]


def _selected(plan: Plan, cache: Cache, targets: list[str] | None) -> tuple[list[Stage], bool]:
    """The stages to consider: the whole graph, or (with targets) what the targets still need plus finished ones."""
    if not targets:
        return plan.stages(), False
    try:
        roots = [plan.find(target) for target in targets]
    except KeyError as exc:
        raise _fail(str(exc)) from None
    needed = required_keys(roots, cache)
    return [s for s in topological(roots) if s.key in needed or cache.is_done(s)], True


@app.command()
def plan(
    ctx: typer.Context,
    config: Annotated[Path, typer.Argument(help="Experiment or evaluation YAML.")],
    overrides: OverridesArg = None,
    target: TargetOpt = None,
) -> None:
    """Print the stage graph with keys, labels and what is cached or missing."""
    settings = _settings(ctx)
    cfg = _load(config, overrides)
    compiled = _compile(cfg)
    stages, subset = _selected(compiled, settings.cache, target)
    _print_plan(compiled, settings.cache, stages, subset=subset)
    console.print(f"config hash: {config_hash(cfg)}")


@app.command()
def run(
    ctx: typer.Context,
    *,
    config: Annotated[Path | None, typer.Argument(help="Experiment YAML (omit with --resume).")] = None,
    overrides: OverridesArg = None,
    dry_run: DryRunOpt = False,
    in_process: InProcessOpt = False,
    keep_going: KeepGoingOpt = False,
    target: TargetOpt = None,
    resume: Annotated[
        Path | None, typer.Option("--resume", help="Continue this run directory (its config.yaml).")
    ] = None,
    time_limit: TimeLimitOpt = None,
    checkpoint_minutes: CheckpointOpt = 10.0,
    stop_margin: StopMarginOpt = 4.0,
) -> None:
    """Run an experiment: compute every missing stage."""
    settings = _settings(ctx)
    executor = "local"
    if resume is not None:
        try:
            cfg: ExperimentConfig = load_config(resume / CONFIG_FILE, overrides or [])
        except ConfigError as exc:
            raise _fail(str(exc)) from None
        run_dir = RunDir(resume.resolve())
        info = run_dir.read()
        compiled = _compile(cfg)
        run_dir.write_plan(compiled, settings.cache)
        target = target or [str(t) for t in info.get("targets", [])] or None
    elif config is not None:
        cfg = _load(config, overrides)
        compiled = _compile(cfg)
        run_dir = _new_run(settings, cfg, compiled, executor)
    else:
        raise _fail("give an experiment file or --resume <run dir>")
    if target:
        run_dir.update(targets=list(target))
    _execute(
        settings,
        compiled,
        run_dir,
        _selected(compiled, settings.cache, target)[0],
        dry_run=dry_run,
        in_process=in_process,
        keep_going=keep_going,
        limits=TimeLimits(time_limit, checkpoint_minutes, stop_margin),
    )


@app.command("ls")
def ls_command(
    ctx: typer.Context,
    tag: Annotated[str | None, typer.Option("--tag", "-t", help="Only runs with this tag.")] = None,
    name: Annotated[str | None, typer.Option("--name", "-n", help="Experiment name pattern (shell-style).")] = None,
) -> None:
    """List runs grouped by experiment and config hash."""
    settings = _settings(ctx)
    runs = list_runs(settings.results, tag=tag, name=name)
    if not runs:
        console.print(f"no runs under {settings.results}")
        return
    table = Table(title=str(settings.results))
    for column in ("experiment", "config", "run", "commit", "status", "final avg", "evals", "tags"):
        table.add_column(column, overflow="fold")
    previous: tuple[str, str] | None = None
    for item in runs:
        group = (item.name, item.config_hash)
        commit = item.git_sha[:7] + _dirty_mark(item.git_dirty) if item.git_sha else "-"
        table.add_row(
            item.name if group != previous else "",
            item.config_hash if group != previous else "",
            item.run_id,
            commit,
            item.status,
            format_value(item.final_average),
            str(len(item.evals)) if item.evals else "",
            ",".join(item.tags),
        )
        previous = group
    console.print(table)


def _dirty_mark(dirty: object) -> str:
    """``+dirty`` for a dirty tree, ``+?`` when unknown (a tree exported without git), nothing when clean."""
    if dirty is None:
        return "+?"
    return "+dirty" if dirty else ""


def _commit(git: dict[str, object]) -> str:
    sha = git.get("sha")
    return f"{str(sha)[:7]}{_dirty_mark(git.get('dirty'))}" if sha else "-"


def _short(task: str) -> str:
    return task.partition("/")[2] or task


def _print_metrics(metrics: MatrixMetrics, complete: bool) -> None:
    if metrics.tasks and metrics.states:
        table = Table(title="score matrix (rows: states, columns: tasks)" + ("" if complete else " - partial"))
        table.add_column("state", overflow="fold")
        for task in metrics.tasks:
            table.add_column(_short(task), justify="right")
        table.add_column("seen avg", justify="right")
        seen = metrics.seen_average or [None] * len(metrics.states)
        for label, row, avg in zip(metrics.states, metrics.values, seen, strict=True):
            table.add_row(escape(label), *(format_value(v) for v in row), format_value(avg))
        console.print(table)
        final = format_value(metrics.final_average)
        note = "" if metrics.final_complete else " (not every task scored)"
        console.print(f"final average: {final}{note}   BWT: {format_value(metrics.bwt)}")
        if len(metrics.benchmark_means) > 1:
            parts = ", ".join(f"{b} {format_value(v)}" for b, v in metrics.benchmark_means.items())
            console.print(f"final per benchmark: {parts}")
    if metrics.heldout_tasks and metrics.heldout_states:
        partial = "" if complete else " - partial"
        held = Table(title=f"held-out sets: {metrics.heldout_label()} (reported){partial}")
        held.add_column("state", overflow="fold")
        for task in metrics.heldout_tasks:
            held.add_column(task, justify="right")
        held.add_column("mean (H)", justify="right")
        averages = metrics.heldout_average or [None] * len(metrics.heldout_states)
        for label, row, avg in zip(metrics.heldout_states, metrics.heldout, averages, strict=True):
            held.add_row(escape(label), *(format_value(v) for v in row), format_value(avg))
        console.print(held)
        other, other_label = (
            (metrics.heldout_full, "all questions")
            if metrics.heldout_score_on == "clean"
            else (metrics.heldout_clean, f"clean subsets for {metrics.heldout_clean_for}")
        )
        if any(v is not None for row in other for v in row):
            extra = Table(title=f"held-out sets: {other_label} (not reported, see eval.heldout.score_on)")
            extra.add_column("state", overflow="fold")
            for task in metrics.heldout_tasks:
                extra.add_column(task, justify="right")
            for label, row in zip(metrics.heldout_states, other, strict=True):
                extra.add_row(escape(label), *(format_value(v) for v in row))
            console.print(extra)


@app.command()
def show(
    run_dir: Annotated[Path, typer.Argument(help="A run directory (or one of its evals/).")],
) -> None:
    """Print a run's score matrix, metrics and held-out table (partial while stages are missing)."""
    run = RunDir(run_dir.resolve())
    info = run.read()
    if not info:
        raise _fail(f"{run_dir} is not a run directory (no run.json)")
    git = info.get("git") or {}
    console.print(
        f"[bold]{info.get('name')}[/bold]  config {info.get('config_hash')}  run {run.path.name}  "
        f"commit {_commit(git)}  status {info.get('status')}"
    )
    if info.get("models"):
        console.print(f"models: {' -> '.join(info['models'])}")
    if info.get("tags"):
        console.print(f"tags: {', '.join(info['tags'])}")
    try:
        metrics, complete = run_metrics(run.path)
    except FileNotFoundError as exc:
        raise _fail(f"cannot read results: {exc}") from None
    _print_metrics(metrics, complete)


if __name__ == "__main__":
    app()
