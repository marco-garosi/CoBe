"""Local executor: run a plan's missing stages on this machine, in dependency order."""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from cobe.runner.cache import Cache
from cobe.runner.exec import StageStoppedError, run_stage, stopped_marker
from cobe.runner.plan import Plan
from cobe.runner.plugins import PLUGINS_ENV
from cobe.runner.results import RunDir, safe_name
from cobe.runner.stage import Resources, Stage
from cobe.runner.stagefile import StageFile
from cobe.runner.status import required_keys
from cobe.train.resume import MINUTES_ENV, RESUME_ENV, STOP_ENV

logger = logging.getLogger(__name__)


class StageFailedError(RuntimeError):
    """Raised when a stage fails (the run stops unless ``keep_going``)."""


@dataclass
class ExecutionReport:
    """What a local execution did: stage labels per outcome, and the keys of the stages that ran or were cached."""

    executed: list[str] = field(default_factory=list)
    cached: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    not_needed: list[str] = field(default_factory=list)
    executed_keys: list[str] = field(default_factory=list)
    cached_keys: list[str] = field(default_factory=list)
    stopped: list[str] = field(default_factory=list)


class StageStoppedLocallyError(StageFailedError):
    """Raised by a subprocess stage that stopped before the time limit (see ``ExecutionReport.stopped``)."""


def resume_env(stop_at: float, checkpoint_minutes: float) -> dict[str, str]:
    """The environment that makes stages checkpoint and stop before ``stop_at`` (unix seconds)."""
    return {RESUME_ENV: "1", MINUTES_ENV: f"{checkpoint_minutes:g}", STOP_ENV: str(int(stop_at))}


@contextlib.contextmanager
def _environ(values: Mapping[str, str]) -> Iterator[None]:
    saved = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def launch_command(stage_file: Path, resources: Resources, python: str = sys.executable) -> list[str]:
    """The command that runs a stage file in a fresh process."""
    if resources.distributed and resources.gpus > 1:
        return [
            python,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={resources.gpus}",
            "-m",
            "cobe.runner.exec",
            str(stage_file),
        ]
    return [python, "-m", "cobe.runner.exec", str(stage_file)]


class LocalExecutor:
    """Runs stages on this machine."""

    def __init__(
        self,
        cache: Cache,
        run_dir: RunDir | None = None,
        *,
        in_process: bool = False,
        plugins: Sequence[str] = (),
        keep_going: bool = False,
        python: str = sys.executable,
        time_limit_minutes: float | None = None,
        checkpoint_minutes: float = 10.0,
        stop_margin_minutes: float = 4.0,
    ) -> None:
        self.cache = cache
        self.run_dir = run_dir
        self.in_process = in_process
        self.plugins = tuple(plugins)
        self.keep_going = keep_going
        self.python = python
        self.time_limit_minutes = time_limit_minutes
        self.checkpoint_minutes = checkpoint_minutes
        self.stop_margin_minutes = stop_margin_minutes
        self._env: dict[str, str] = {}

    def _paths(self, index: int, stage: Stage, label: str) -> tuple[Path, Path]:
        if self.run_dir is not None:
            return (
                self.run_dir.job_path(index, label, ".json", kind=stage.kind),
                self.run_dir.job_path(index, label, ".log", kind=stage.kind),
            )
        folder = self.cache.root / ".stagefiles"
        return folder / f"{stage.key}.json", folder / f"{stage.key}_{safe_name(label)}.log"

    def _subprocess(self, command: list[str], log_path: Path, spec_path: Path) -> None:
        env = dict(os.environ)
        env.update(self._env)
        if self.plugins:
            env[PLUGINS_ENV] = ",".join(self.plugins)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"$ {' '.join(command)}\n")
            log.flush()
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1
            )
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line)
                log.write(line)
            code = process.wait()
        if stopped_marker(spec_path).exists():
            msg = f"stopped before the time limit (exit status {code}); log: {log_path}"
            raise StageStoppedLocallyError(msg)
        if code != 0:
            msg = f"exit status {code}; log: {log_path}"
            raise StageFailedError(msg)

    def run(self, plan: Plan, stages: Sequence[Stage] | None = None) -> ExecutionReport:
        """Run every missing stage of ``plan`` (or of ``stages``, a subset in execution order)."""
        report = ExecutionReport()
        self._env = {}
        if self.time_limit_minutes is not None:
            budget = max(0.0, self.time_limit_minutes - self.stop_margin_minutes)
            self._env = resume_env(time.time() + 60.0 * budget, self.checkpoint_minutes)
        failed: set[str] = set()
        todo = list(stages) if stages is not None else plan.stages()
        needed = required_keys(todo if stages is not None else plan.targets(), self.cache)
        for index, stage in enumerate(todo):
            label = plan.label(stage)
            if stage.is_external:
                if not self.cache.is_done(stage):
                    msg = f"external directory of {label} does not exist: {stage.params['path']}"
                    raise StageFailedError(msg)
                continue
            if self.cache.is_done(stage):
                report.cached.append(label)
                report.cached_keys.append(stage.key)
                continue
            if stage.key not in needed:
                report.not_needed.append(label)
                continue
            if any(inp.key in failed for inp in stage.inputs.values()):
                failed.add(stage.key)
                report.skipped.append(label)
                continue
            resources = plan.resources_for(stage)
            spec_path, log_path = self._paths(index, stage, label)
            spec = StageFile.from_stage(
                stage,
                self.cache,
                resources=resources,
                plugins=self.plugins,
                run_dir=None if self.run_dir is None else self.run_dir.path,
            )
            spec.write(spec_path)
            logger.info("[%d/%d] %s (%s)", index + 1, len(todo), label, stage.kind)
            try:
                if self.in_process and not (resources.distributed and resources.gpus > 1):
                    with _environ(self._env):
                        run_stage(spec)
                else:
                    self._subprocess(launch_command(spec_path, resources, self.python), log_path, spec_path)
            except (StageStoppedError, StageStoppedLocallyError) as exc:
                report.stopped.append(label)
                logger.info("stage %s stopped before the time limit: run again to continue (%s)", label, exc)
                break
            except Exception as exc:
                failed.add(stage.key)
                report.failed.append(label)
                logger.error("stage %s failed: %s", label, exc)
                if not self.keep_going:
                    msg = f"stage {label} ({stage.kind}, key {stage.key}) failed: {exc}"
                    raise StageFailedError(msg) from exc
                continue
            report.executed.append(label)
            report.executed_keys.append(stage.key)
        return report
