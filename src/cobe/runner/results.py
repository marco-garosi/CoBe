"""Results layout: one directory per run, grouped by experiment name and config hash."""

from __future__ import annotations

import fnmatch
import os
import re
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from cobe.eval.cells import StateRow
from cobe.eval.metrics import MatrixMetrics, compute_metrics
from cobe.runner.cache import Cache, read_json, write_json
from cobe.runner.plan import Plan
from cobe.runner.provenance import git_diff, git_info, host, now, package_versions

RUN_FILE = "run.json"
PLAN_FILE = "plan.json"
CONFIG_FILE = "config.yaml"
MATRIX_FILE = "matrix.json"


def safe_name(label: str) -> str:
    """A file-name-safe version of a stage label (``/`` -> ``--``, other unusual characters -> ``_``)."""
    text = label.replace("/", "--")
    return re.sub(r"[^A-Za-z0-9._:@+=-]+", "_", text).strip("_") or "stage"


def _relative_link(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(os.path.relpath(target, link.parent))


@dataclass
class RunDir:
    """A run directory."""

    path: Path

    @classmethod
    def create(cls, results_root: Path, name: str, config_hash: str, *, parent: Path | None = None) -> RunDir:
        """Create a new run directory."""
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = (parent / "evals") if parent is not None else (results_root / safe_name(name) / config_hash / "runs")
        candidate = base / f"{stamp}_{git_info().short}"
        suffix = 1
        while candidate.exists():
            suffix += 1
            candidate = base / f"{stamp}_{git_info().short}-{suffix}"
        candidate.mkdir(parents=True)
        return cls(candidate.resolve())

    @property
    def run_file(self) -> Path:
        """``run.json``."""
        return self.path / RUN_FILE

    def read(self) -> dict[str, Any]:
        """Contents of ``run.json`` (empty before :meth:`init`)."""
        if not self.run_file.is_file():
            return {}
        data: dict[str, Any] = read_json(self.run_file)
        return data

    def update(self, **fields: Any) -> None:
        """Merge fields into ``run.json``."""
        data = self.read()
        data.update(fields)
        write_json(self.run_file, data)

    def init(
        self,
        *,
        name: str,
        kind: str,
        tags: Iterable[str],
        config_hash: str,
        config_yaml: str,
        cache: Cache,
        executor: str,
    ) -> None:
        """Write ``config.yaml``, ``run.json`` (and ``git.diff`` for a dirty tree)."""
        (self.path / CONFIG_FILE).write_text(config_yaml, encoding="utf-8")
        git = git_info()
        diff_name = None
        if git.dirty:
            diff_name = "git.diff"
            (self.path / diff_name).write_text(git_diff(), encoding="utf-8")
        self.update(
            name=name,
            kind=kind,
            tags=list(tags),
            config_hash=config_hash,
            created=now(),
            host=host(),
            command=" ".join(sys.argv),
            executor=executor,
            cache_root=str(cache.root),
            git={"sha": git.sha, "dirty": git.dirty, "diff": diff_name, "source": git.source},
            versions=package_versions(),
            status="planned",
            slurm={},
        )

    def write_plan(self, plan: Plan, cache: Cache) -> None:
        """Write ``plan.json``, record the stages in ``run.json`` and link every stage directory by label."""
        write_json(self.path / PLAN_FILE, plan.to_json())
        stages = plan.stages()
        self.update(
            models=list(plan.models),
            stages=[{"key": s.key, "kind": s.kind, "label": plan.label(s)} for s in stages],
            metrics_key=None if plan.metrics is None else plan.metrics.key,
        )
        used: set[str] = set()
        for stage in stages:
            name = safe_name(plan.label(stage))
            if name in used:
                name = f"{name}_{stage.key[:8]}"
            used.add(name)
            _relative_link(self.path / "stages" / name, cache.dir(stage))
        if plan.metrics is not None:
            _relative_link(self.path / "metrics", cache.dir(plan.metrics))

    def job_path(self, index: int, label: str, suffix: str, kind: str | None = None) -> Path:
        """Path of a per-stage file in ``jobs/`` (stage files, logs) or ``slurm/`` (scripts)."""
        folder = "slurm" if suffix == ".sbatch" else "jobs"
        middle = f".{kind}" if kind else ""
        return self.path / folder / f"{index:03d}_{safe_name(label)}{middle}{suffix}"


def load_plan_json(run: Path) -> dict[str, Any]:
    """``plan.json`` of a run directory."""
    data: dict[str, Any] = read_json(run / PLAN_FILE)
    return data


def run_metrics(run: Path) -> tuple[MatrixMetrics, bool]:
    """The run's metrics, complete or partial."""
    matrix = run / "metrics" / MATRIX_FILE
    if matrix.is_file():
        return MatrixMetrics.from_json(read_json(matrix)), True
    plan = load_plan_json(run)
    info: dict[str, Any] = read_json(run / RUN_FILE)
    cache = Path(str(info["cache_root"]))

    def scores(
        cells: Iterable[Mapping[str, Any]], details: Mapping[str, str] | None = None
    ) -> dict[tuple[str, str], float]:
        """Headline values of the finished cells, or with ``details`` (task -> key) their clean-subset scores."""
        out: dict[tuple[str, str], float] = {}
        for cell in cells:
            ref = cell["score"]
            path = cache / str(ref["kind"]) / str(ref["key"]) / "score.json"
            task = str(cell["task"])
            if not path.is_file() or (details is not None and task not in details):
                continue
            data = read_json(path)
            value = data["value"] if details is None else (data.get("details") or {}).get(details[task])
            if value is not None:
                out[(str(cell["state"]), task)] = float(value)
        return out

    rows = [StateRow(s["label"], tuple(s["own"]), tuple(s["seen"])) for s in plan["states"]]
    clean_details = {str(k): str(v) for k, v in (plan.get("heldout_clean_details") or {}).items()}
    metrics = compute_metrics(
        rows,
        plan["matrix_tasks"],
        scores(plan["cells"]),
        heldout_states=plan["heldout_states"],
        heldout_tasks=plan["heldout_tasks"],
        heldout_scores=scores(plan["heldout"]),
        heldout_clean_scores=scores(plan["heldout"], clean_details),
        heldout_score_on=str(plan.get("heldout_score_on", "full")),
        heldout_clean_for=plan.get("heldout_clean_for"),
    )
    return metrics, False


@dataclass
class RunSummary:
    """One line of ``cobe ls``."""

    path: Path
    name: str
    config_hash: str
    run_id: str
    kind: str
    tags: list[str]
    git_sha: str | None
    git_dirty: bool | None
    status: str
    created: str
    final_average: float | None = None
    evals: list[Path] = field(default_factory=list)


def _status(run: Path, info: Mapping[str, Any]) -> str:
    if (run / "metrics" / MATRIX_FILE).is_file():
        return "done"
    return str(info.get("status", "unknown"))


def list_runs(results_root: Path, *, tag: str | None = None, name: str | None = None) -> list[RunSummary]:
    """Every run under ``results_root`` (grouped order: name, config hash, run id)."""
    out: list[RunSummary] = []
    if not results_root.is_dir():
        return out
    for run_file in sorted(results_root.glob(f"*/*/runs/*/{RUN_FILE}")):
        run = run_file.parent
        info: dict[str, Any] = read_json(run_file)
        run_name = str(info.get("name", run.parents[2].name))
        tags = [str(t) for t in info.get("tags", [])]
        if tag is not None and tag not in tags:
            continue
        if name is not None and not fnmatch.fnmatch(run_name, name):
            continue
        git = info.get("git") or {}
        status = _status(run, info)
        final = None
        if status == "done":
            final = MatrixMetrics.from_json(read_json(run / "metrics" / MATRIX_FILE)).final_average
        out.append(
            RunSummary(
                path=run,
                name=run_name,
                config_hash=str(info.get("config_hash", run.parents[1].name)),
                run_id=run.name,
                kind=str(info.get("kind", "experiment")),
                tags=tags,
                git_sha=git.get("sha"),
                git_dirty=None if git.get("dirty") is None else bool(git.get("dirty")),
                status=status,
                created=str(info.get("created", "")),
                final_average=final,
                evals=sorted(p.parent for p in run.glob(f"evals/*/{RUN_FILE}")),
            )
        )
    return out
