"""Provenance: which code, machine and job produced an output."""

from __future__ import annotations

import functools
import importlib.metadata
import logging
import os
import platform
import re
import socket
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cobe

logger = logging.getLogger(__name__)

SOURCE_ROOT = Path(cobe.__file__).resolve().parents[2]

REVISION_FILE = ".source-revision"

_SHA = re.compile(r"[0-9a-fA-F]{7,64}")


@dataclass(frozen=True, slots=True)
class GitInfo:
    """Git state of the source tree."""

    sha: str | None
    dirty: bool | None
    source: str = "git"

    @property
    def short(self) -> str:
        """Seven-character commit hash, or ``"nogit"``."""
        return self.sha[:7] if self.sha else "nogit"


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout


def read_source_revision(root: Path) -> str | None:
    """The commit hash written in ``<root>/.source-revision`` (first hexadecimal token), if any."""
    path = root / REVISION_FILE
    if not path.is_file():
        return None
    for token in path.read_text(encoding="utf-8", errors="ignore").split():
        if _SHA.fullmatch(token):
            return token.lower()
    return None


def read_git_info(root: Path) -> GitInfo:
    """Commit and dirty flag of the source tree at ``root``."""
    top = _git(root, "rev-parse", "--show-toplevel")
    if top is not None and Path(top.strip()).resolve() == root.resolve():
        sha = _git(root, "rev-parse", "HEAD")
        if sha is not None:
            status = _git(root, "status", "--porcelain", "--untracked-files=no") or ""
            return GitInfo(sha=sha.strip(), dirty=bool(status.strip()), source="git")
    revision = read_source_revision(root)
    if revision is not None:
        return GitInfo(sha=revision, dirty=None, source="source-revision")
    return GitInfo(sha=None, dirty=None, source="none")


@functools.cache
def git_info() -> GitInfo:
    """Return the git state of the installed source tree (cached per process)."""
    return read_git_info(SOURCE_ROOT)


def git_diff() -> str:
    """Return ``git diff HEAD`` of the source tree (empty when clean or outside git)."""
    if git_info().source != "git":
        return ""
    return _git(SOURCE_ROOT, "diff", "HEAD") or ""


def package_versions() -> dict[str, str]:
    """Versions of Python and the libraries that change numbers (without importing them)."""
    versions = {"python": platform.python_version()}
    for name in ("cobe", "torch", "transformers", "accelerate", "numpy", "pillow"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def host() -> str:
    """Name of this machine."""
    return socket.gethostname()


def slurm_job_id() -> str | None:
    """Slurm job id of this process (array jobs as ``<job>_<task>``), ``None`` outside Slurm."""
    job = os.environ.get("SLURM_JOB_ID")
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if job and task:
        return f"{os.environ.get('SLURM_ARRAY_JOB_ID', job)}_{task}"
    return job


def now() -> str:
    """Current UTC time, ISO 8601 with seconds."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def provenance(started: str, *, imported_from: str | None = None) -> dict[str, object]:
    """Provenance record of an output finished now."""
    git = git_info()
    record: dict[str, object] = {
        "git_sha": git.sha,
        "git_dirty": git.dirty,
        "git_source": git.source,
        "start": started,
        "end": now(),
        "host": host(),
        "slurm_job_id": slurm_job_id(),
        "versions": package_versions(),
    }
    if imported_from is not None:
        record["imported_from"] = imported_from
    return record
