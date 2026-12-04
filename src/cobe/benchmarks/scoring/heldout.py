"""Held-out ("clean") subsets: questions that share no dataset with a training benchmark."""

from __future__ import annotations

import logging
from abc import abstractmethod
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import ClassVar

from cobe.benchmarks.base import Benchmark, BenchmarkConfig, Scorer, Split, Task
from cobe.benchmarks.scoring.matching import meta_flags
from cobe.data.rows import Row

logger = logging.getLogger(__name__)

TRAINING_BENCHMARKS = ("ucit", "coin", "trigap")

OVERLAP: dict[str, frozenset[str]] = {
    "ucit": frozenset({"ImageNet-R", "ArxivQA", "VizWiz", "IconQA", "CLEVR-family", "Flickr30k"}),
    "coin": frozenset(
        {
            "ScienceQA",
            "TextVQA",
            "ImageNet",
            "GQA",
            "VizWiz",
            "RefCOCO",
            "VQA2.0",
            "OCR-VQA",
            "COCO-train2014",
            "COCO-2017",
        }
    ),
    "trigap": frozenset(
        {
            "PMC-VQA",
            "DocVQA",
            "ChartQA",
            "IconQA",
            "InfographicVQA",
            "ArxivQA",
            "Roadside",
            "ChemVQA",
            "FloodNet",
            "CLEVR-family",
        }
    ),
}

CANONICAL: dict[str, str] = {
    "ScienceQA_TEST": "ScienceQA",
    "ScienceQA": "ScienceQA",
    "scienceqa": "ScienceQA",
    "IconQA": "IconQA",
    "CLEVR-Math": "CLEVR-family",
    "Super-CLEVR": "CLEVR-family",
    "Clevr": "CLEVR-family",
    "ChartQA": "ChartQA",
    "DocVQA": "DocVQA",
    "VQA2.0": "VQA2.0",
    "TextVQA": "TextVQA",
    "TextVQA test-split": "TextVQA",
    "VizWiz": "VizWiz",
    "PMC-VQA": "PMC-VQA",
    "COCO train2014": "COCO-train2014",
    "vsr-train2017": "COCO-2017",
    "vsr-val2017": "COCO-2017",
    "A-OKVQA": "COCO-2017",
}


def canonical(name: str) -> str:
    """Return the canonical dataset name (unknown names are returned unchanged)."""
    return CANONICAL.get(str(name), str(name))


def overlaps(origins: Iterable[str]) -> dict[str, bool]:
    """Return, per training benchmark, whether any of the canonical ``origins`` is one of its datasets."""
    found = set(origins)
    return {bench: bool(found & OVERLAP[bench]) for bench in TRAINING_BENCHMARKS}


def clean_subset_name(bench: str) -> str:
    """Prefix of a training benchmark's clean-subset scores in a held-out score's ``details`` (``"clean-ucit"``)."""
    return f"clean-{bench}"


def clean_subset(rows: Sequence[Row], bench: str) -> tuple[Row, ...]:
    """The rows clean for one training benchmark (``meta["overlaps"][bench]`` false), in the given order."""
    keep: list[Row] = []
    for row in rows:
        flags = meta_flags(row, "overlaps")
        if bench not in flags:
            msg = f"{row.task} row {row.uid!r} has no overlap flag for {bench!r}; prepare the data again"
            raise ValueError(msg)
        if not flags[bench]:
            keep.append(row)
    return tuple(keep)


class HeldoutTask(Task):
    """A held-out set's only task, ``"<set>/full"``: every question, scored with every clean subset in ``details``."""

    def __init__(self, owner: HeldoutBenchmark, name: str, title: str) -> None:
        super().__init__(owner.registry_name, name, title)
        self.owner = owner

    @property
    def splits(self) -> frozenset[Split]:
        """Test only."""
        return frozenset({Split.TEST})

    def rows(self, split: Split) -> Sequence[Row]:
        """Every question of the set."""
        if Split(split) is not Split.TEST:
            msg = f"{self.id} has only a test split"
            raise KeyError(msg)
        return self.owner.all_rows()

    def scorer(self) -> Scorer:
        """The owner's scorer, which also reports every clean subset in ``details``."""
        return self.owner.make_scorer()

    def clean_detail(self, training_benchmark: str) -> str | None:
        """``"clean-<benchmark>/<metric>"`` for a training benchmark with a clean subset (:data:`TRAINING_BENCHMARKS`).
        """
        if training_benchmark not in TRAINING_BENCHMARKS:
            return None
        return f"{clean_subset_name(training_benchmark)}/{self.owner.clean_metric}"


class HeldoutBenchmark(Benchmark):
    """A held-out evaluation set: one task with every question, ``"<name>/full"``."""

    title: ClassVar[str] = ""
    clean_metric: ClassVar[str] = ""

    def __init__(self, config: BenchmarkConfig) -> None:
        super().__init__(config)
        self._all: tuple[Row, ...] | None = None
        self._full = HeldoutTask(self, "full", self.title)

    def tasks(self) -> Sequence[Task]:
        """The full set."""
        return (self._full,)

    def task(self, name: str) -> Task:
        """Return ``"full"``."""
        if name == self._full.name:
            return self._full
        if name.startswith("clean-"):
            msg = (
                f"{self.registry_name}/{name}: clean subsets are not evaluated as tasks; evaluate "
                f"{self.registry_name} (all questions) and report the clean score with eval.heldout.score_on: clean"
            )
            raise KeyError(msg)
        msg = f"benchmark {self.registry_name!r} has no task {name!r}; tasks: {self._full.name}"
        raise KeyError(msg)

    def root(self) -> Path:
        """The prepared data folder."""
        if self.config.root is None:
            msg = f"{self.registry_name} needs its data folder: set COBE_DATA or the benchmark root"
            raise FileNotFoundError(msg)
        return self.config.root

    def all_rows(self) -> tuple[Row, ...]:
        """Every question of the set, loaded once (``task`` = the full set's id)."""
        if self._all is None:
            self._all = tuple(self.load_rows(self._full.id))
            logger.debug("%s: %d rows", self._full.id, len(self._all))
        return self._all

    @abstractmethod
    def load_rows(self, task_id: str) -> Sequence[Row]:
        """Read every question of the set, with ``meta["overlaps"]`` (training benchmark -> bool)."""

    @abstractmethod
    def make_scorer(self) -> Scorer:
        """The set's scorer, reporting every clean subset's score in ``details``."""
