"""Run stages from stage files in this process: ``python -m cobe.runner.exec <stage file> [<stage file> ...]``."""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from cobe.runner import distributed
from cobe.runner.cache import Cache, stage_record
from cobe.runner.context import ExecContext
from cobe.runner.plugins import load_plugins
from cobe.runner.provenance import now
from cobe.runner.stage import EXTERNAL_KIND, resolve_stage_fn
from cobe.runner.stagefile import StageFile
from cobe.runner.states import release_cached
from cobe.train.resume import EXIT_STOPPED

logger = logging.getLogger(__name__)


_KEEPS_CACHED_MODEL = frozenset({"eval.generate", "eval.score", "metrics"})


STOPPED_FILE = "STOPPED"
STOPPED_SUFFIX = ".stopped"


class StageInputMissingError(RuntimeError):
    """Raised when a stage's input has not been produced."""


class StageStoppedError(RuntimeError):
    """A stage stopped before the time limit; its partial output is kept, unpublished, for the next run."""


def stopped_marker(stage_file: Path) -> Path:
    """The marker an executor finds next to the stage file of a stopped stage."""
    return stage_file.with_name(stage_file.name + STOPPED_SUFFIX)


def run_stage(spec: StageFile, *, lock_timeout: float | None = None) -> bool:
    """Run one stage unless it is already done."""
    if spec.kind == EXTERNAL_KIND:
        return False
    if spec.kind not in _KEEPS_CACHED_MODEL:
        release_cached()
    load_plugins(spec.plugins)
    cache = Cache(Path(spec.cache_root))
    rank = distributed.rank()
    world = distributed.world_size()
    lock = cache.lock(spec, timeout=lock_timeout) if rank == 0 else contextlib.nullcontext()
    with lock:
        done = distributed.broadcast(cache.is_done(spec) if rank == 0 else False)
        if done:
            logger.info("stage %s (%s) is already done", spec.label or spec.key, spec.kind)
            return False
        for name, ref in spec.inputs.items():
            path = Path(ref.dir)
            if not path.exists():
                msg = f"input {name!r} of stage {spec.label or spec.key} is missing: {ref.kind}/{ref.key} at {path}"
                raise StageInputMissingError(msg)
        partial = cache.partial_dir(spec)
        if rank == 0:
            partial.mkdir(parents=True, exist_ok=True)
            (partial / STOPPED_FILE).unlink(missing_ok=True)
        distributed.barrier()
        started = now()
        logger.info("running stage %s (%s, key %s) on %d process(es)", spec.label, spec.kind, spec.key, world)
        context = ExecContext(
            partial,
            spec.params,
            {name: Path(ref.dir) for name, ref in spec.inputs.items()},
            rank=rank,
            world_size=world,
            label=spec.label,
            key=spec.key,
        )
        body = resolve_stage_fn(spec.fn)
        try:
            body(context)
        except SystemExit as exc:
            if exc.code != EXIT_STOPPED:
                raise
            if rank == 0:
                (partial / STOPPED_FILE).write_text(f"stopped at {now()}\n", encoding="utf-8")
            logger.info("stage %s stopped before the time limit; its checkpoints stay in %s", spec.label, partial)
            msg = f"stage {spec.label or spec.key} stopped before the time limit (run it again to continue)"
            raise StageStoppedError(msg) from exc
        distributed.barrier()
        if rank == 0:
            record = stage_record(
                spec,
                label=spec.label,
                fn=spec.fn,
                version=spec.version,
                inputs={name: ref.key for name, ref in spec.inputs.items()},
                started=started,
                resources=spec.resources,
            )
            out = cache.publish(spec, record)
            logger.info("published %s", out)
        distributed.barrier()
    return True


def under_torchrun() -> bool:
    """Whether torchrun (its elastic agent) started this process."""
    return "TORCHELASTIC_RUN_ID" in os.environ


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m cobe.runner.exec", description=__doc__)
    parser.add_argument("stage_files", nargs="+", type=Path, help="stage files to run in order")
    parser.add_argument("--lock-timeout", type=float, default=None, help="seconds to wait for a stage's lock")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    created = distributed.init_distributed()
    logging.basicConfig(
        level=args.log_level.upper(),
        format=f"%(asctime)s [rank {distributed.rank()}] %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    try:
        specs = [StageFile.read(path) for path in args.stage_files]
        for spec in specs:
            load_plugins(spec.plugins)
        if distributed.rank() == 0:
            for path in args.stage_files:
                stopped_marker(path).unlink(missing_ok=True)
        for path, spec in zip(args.stage_files, specs, strict=True):
            try:
                run_stage(spec, lock_timeout=args.lock_timeout)
            except StageStoppedError as exc:
                if distributed.rank() == 0:
                    stopped_marker(path).write_text(f"{exc}\n", encoding="utf-8")
                code = 0 if under_torchrun() else EXIT_STOPPED
                logger.info("%s; exit %d", exc, code)
                return code
    finally:
        if created:
            distributed.destroy()
    return 0


if __name__ == "__main__":
    sys.exit(main())
