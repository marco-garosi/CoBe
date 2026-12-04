"""Mid-task checkpoints, so that a training step cut by a job's time limit continues in the next job."""

from __future__ import annotations

import json
import logging
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cobe.train import distributed

logger = logging.getLogger(__name__)

EXIT_STOPPED = 75
DIRNAME = "resume"
RESUME_ENV, MINUTES_ENV, STOP_ENV = "COBE_RESUME", "COBE_CKPT_MINUTES", "COBE_STOP_AT"


class ResumeRefusedError(RuntimeError):
    """A checkpoint exists but was written by another configuration (or is incomplete for this rank)."""


class StageStoppedError(SystemExit):
    """A stage stopped at ``COBE_STOP_AT`` with its checkpoint saved; a later job continues it (exit code 75)."""

    def __init__(self) -> None:
        super().__init__(EXIT_STOPPED)


def stop_time() -> float | None:
    """``COBE_STOP_AT`` (unix seconds), or ``None`` when unset."""
    raw = os.environ.get(STOP_ENV) or ""
    return float(raw) if raw else None


def stop_due(now: float | None = None) -> bool:
    """True once ``COBE_STOP_AT`` has passed (stages without checkpoints of their own stop at a step boundary)."""
    limit = stop_time()
    return limit is not None and (time.time() if now is None else now) >= limit


def enabled() -> bool:
    """True when ``COBE_RESUME`` is set to anything but ``0``."""
    return os.environ.get(RESUME_ENV, "0") not in ("", "0")


def rng_state(device: torch.device | None = None) -> dict[str, Any]:
    """This process's random states: torch (CPU), the current CUDA device's, python's and numpy's."""
    out: dict[str, Any] = {"torch": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()}
    if device is not None and device.type == "cuda":
        out["cuda"] = torch.cuda.get_rng_state(device)
    return out


def set_rng_state(state: dict[str, Any], device: torch.device | None = None) -> None:
    """Restore :func:`rng_state`'s output."""
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "cuda" in state and device is not None and device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def _plain(obj: Any) -> Any:
    """The stamp as JSON stores it (tuples -> lists, int keys -> strings), so it compares equal to its saved copy."""
    return json.loads(json.dumps(obj, sort_keys=True))


class Resume:
    """One trainer's checkpoints."""

    def __init__(
        self,
        out_dir: Path,
        stamp: dict[str, Any] | None,
        device: torch.device | None = None,
        *,
        on: bool | None = None,
        every_minutes: float | None = None,
        stop_at: float | None = None,
    ) -> None:
        self.on = enabled() if on is None else on
        self.root = Path(out_dir) / DIRNAME
        self.stamp = _plain(stamp) if self.on else None
        self.device = device
        self.rank = distributed.rank()
        self.world = distributed.world_size()
        minutes = every_minutes if every_minutes is not None else float(os.environ.get(MINUTES_ENV) or 15)
        self.every = 60.0 * minutes
        self.stop_at = stop_time() if stop_at is None else stop_at
        self.last = time.time()
        if self.on and self.rank == 0:
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / "STOPPED").unlink(missing_ok=True)
        self._barrier()

    def _barrier(self) -> None:
        if self.on:
            distributed.barrier()

    def latest(self) -> Path | None:
        """The latest complete checkpoint directory, if any."""
        if not self.on or not self.root.is_dir():
            return None
        done = sorted(
            p
            for p in self.root.glob("ckpt-*")
            if p.is_dir() and not p.name.endswith(".tmp") and (p / "COMPLETE").exists()
        )
        return done[-1] if done else None

    def load(self) -> dict[str, Any] | None:
        """This rank's part of the latest complete checkpoint, or None (off, or nothing saved yet)."""
        if not self.on:
            return None
        path = self.latest()
        if path is None:
            if self.rank == 0:
                logger.info("[resume] no complete checkpoint in %s: starting at step 0", self.root)
            return None
        meta = json.loads((path / "meta.json").read_text())
        if meta.get("stamp") != self.stamp or int(meta.get("world", -1)) != self.world:
            saved_stamp = meta.get("stamp") or {}
            own = self.stamp or {}
            diff = sorted(k for k in set(saved_stamp) | set(own) if saved_stamp.get(k) != own.get(k))
            msg = (
                f"[resume] refusing: {path} was written by another configuration (differs in "
                f"{diff or ['world size']}; saved world {meta.get('world')}, this run {self.world}); "
                f"move {self.root} aside to train this task from its start"
            )
            raise ResumeRefusedError(msg)
        mine = path / f"rank{self.rank}.pt"
        if not mine.exists():
            msg = f"[resume] refusing: {path} has no file of rank {self.rank}"
            raise ResumeRefusedError(msg)
        blob: dict[str, Any] = torch.load(mine, map_location="cpu", weights_only=False)
        if int(blob["step"]) != int(meta["step"]):
            msg = f"[resume] refusing: {mine} holds step {blob['step']}, its checkpoint says {meta['step']}"
            raise ResumeRefusedError(msg)
        return blob

    def continuing(self, step: int, total: int) -> None:
        """Log the restart point."""
        if self.rank == 0:
            logger.info("[resume] continuing from step %d/%d", step, total)

    def due(self, step: int, total: int) -> int:
        """0 = go on, 1 = write a checkpoint, 2 = write a checkpoint and stop."""
        if not self.on or step >= total:
            return 0
        action = 0
        if self.rank == 0:
            now = time.time()
            if self.stop_at is not None and now >= self.stop_at:
                action = 2
            elif now - self.last >= self.every:
                action = 1
        return distributed.broadcast_int(action, self.device if self.device is not None else torch.device("cpu"))

    def save(self, step: int, total: int, payload: dict[str, Any]) -> Path:
        """Every rank writes its ``payload``; rank 0 completes and publishes the checkpoint."""
        tmp, final = self.root / f"ckpt-{step:08d}.tmp", self.root / f"ckpt-{step:08d}"
        if self.rank == 0:
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir(parents=True)
        self._barrier()
        part = tmp / f"rank{self.rank}.pt.part"
        with part.open("wb") as handle:
            torch.save(dict(payload, step=int(step)), handle)
            handle.flush()
            os.fsync(handle.fileno())
        part.replace(tmp / f"rank{self.rank}.pt")
        self._barrier()
        if self.rank == 0:
            missing = [r for r in range(self.world) if not (tmp / f"rank{r}.pt").exists()]
            if missing:
                msg = f"[resume] checkpoint at step {step}: no file from ranks {missing}"
                raise RuntimeError(msg)
            meta = {
                "stamp": self.stamp,
                "step": int(step),
                "total": int(total),
                "world": self.world,
                "time": time.time(),
            }
            (tmp / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=1) + "\n")
            (tmp / "COMPLETE").write_text(f"{step}\n")
            old = None
            if final.exists():
                old = self.root / f"old-{step:08d}"
                final.replace(old)
            tmp.replace(final)
            for p in [*self.root.glob("ckpt-*"), *([old] if old else [])]:
                if p != final:
                    shutil.rmtree(p, ignore_errors=True)
        self._barrier()
        self.last = time.time()
        return final

    def stop(self, step: int, total: int) -> None:
        """After :meth:`save`: leave without the final state; the next job continues from this checkpoint."""
        if self.rank == 0:
            info = {
                "step": int(step),
                "total": int(total),
                "time": time.time(),
                "attempt": os.environ.get("SLURM_JOB_ID"),
            }
            (self.root / "STOPPED").write_text(json.dumps(info) + "\n")
            logger.info("[resume] stopped at step %d/%d, checkpoint saved", step, total)
        self._barrier()
        distributed.destroy()
        raise StageStoppedError

    def finish(self) -> None:
        """After the final save: nothing is left to resume."""
        if self.on and self.rank == 0:
            shutil.rmtree(self.root, ignore_errors=True)
