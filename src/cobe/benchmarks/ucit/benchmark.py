"""UCIT: six instruction-tuning tasks learned in sequence (as packaged by PRISM)."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from cobe.benchmarks.base import Benchmark, BenchmarkConfig, Scorer, Split, Task
from cobe.benchmarks.scoring.accuracy import ExactMatchScorer
from cobe.benchmarks.scoring.caption import CaptionScorer
from cobe.benchmarks.ucit.prism_format import coco_references, to_test_row, train_rows
from cobe.data.rows import Row
from cobe.registry import benchmark
from cobe.typing import JSON

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class UCITTaskSpec:
    """Files of one UCIT task."""

    name: str
    title: str
    folder: str
    train_file: str
    test_file: str = "test_3000.json"
    captions_file: str | None = None

    @property
    def is_caption(self) -> bool:
        """True for the captioning tasks (scored with the caption average)."""
        return self.captions_file is not None


FLICKR30K_CAPTIONS = "val_coco_type_3000.json"
UCIT_TASKS: tuple[UCITTaskSpec, ...] = (
    UCITTaskSpec("imagenet-r", "ImageNet-R", "ImageNet-R", "train.json"),
    UCITTaskSpec("arxivqa", "ArxivQA", "ArxivQA", "train_4w.json"),
    UCITTaskSpec("vizwiz", "VizWiz", "VizWiz", "train.json", captions_file="val_coco_type_3000.json"),
    UCITTaskSpec("iconqa", "IconQA", "IconQA", "train.json"),
    UCITTaskSpec("clevr", "CLEVR", "CLEVR", "train_4w.json"),
    UCITTaskSpec("flickr30k", "Flickr30k", "Flickr30k", "train_brief_4w.json", captions_file=FLICKR30K_CAPTIONS),
)


class UCITConfig(BenchmarkConfig):
    """UCIT data locations."""

    instructions: Path | None = None
    images: Path | None = None

    def instructions_dir(self) -> Path:
        """The instructions folder."""
        if self.instructions is not None:
            return self.instructions
        if self.root is not None:
            return self.root / "instructions"
        msg = "UCIT needs its data location: set COBE_DATA, the benchmark root or `instructions`"
        raise FileNotFoundError(msg)

    def images_dir(self) -> Path:
        """The image root, absolute (never opened here)."""
        if self.images is not None:
            return self.images.absolute()
        if self.root is not None:
            return (self.root / "images").absolute()
        msg = "UCIT needs its image root: set COBE_DATA, the benchmark root or `images`"
        raise FileNotFoundError(msg)


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


class UCITTask(Task):
    """One UCIT task: rows read lazily from PRISM's instruction files (cached per split)."""

    def __init__(self, benchmark_name: str, spec: UCITTaskSpec, config: UCITConfig) -> None:
        super().__init__(benchmark_name, spec.name, spec.title)
        self.spec = spec
        self.config = config
        self._rows: dict[Split, tuple[Row, ...]] = {}

    @property
    def splits(self) -> frozenset[Split]:
        """Train and test."""
        return frozenset({Split.TRAIN, Split.TEST})

    def file(self, split: Split) -> Path:
        """The instruction file of ``split``."""
        name = self.spec.train_file if Split(split) is Split.TRAIN else self.spec.test_file
        return self.config.instructions_dir() / self.spec.folder / name

    def captions_file(self) -> Path | None:
        """The COCO-style caption reference file (caption tasks), else ``None``."""
        if self.spec.captions_file is None:
            return None
        return self.config.instructions_dir() / self.spec.folder / self.spec.captions_file

    def rows(self, split: Split) -> Sequence[Row]:
        """Rows of ``split`` in file order."""
        key = Split(split)
        if key not in self.splits:
            msg = f"{self.id} has no split {split!r}"
            raise KeyError(msg)
        if key not in self._rows:
            self._rows[key] = tuple(self._load(key))
            logger.debug("%s %s: %d rows", self.id, key, len(self._rows[key]))
        return self._rows[key]

    def _load(self, split: Split) -> list[Row]:
        records = _read_json(self.file(split))
        images = self.config.images_dir()
        if split is Split.TRAIN:
            return train_rows(records, self.id, images)
        metas: list[dict[str, JSON]] = [{} for _ in records]
        captions = self.captions_file()
        if captions is not None:
            refs = coco_references(_read_json(captions), [str(r["question_id"]) for r in records])
            for meta, (image_id, references) in zip(metas, refs, strict=True):
                meta["coco_image_id"] = image_id
                meta["references"] = list(references)
        return [to_test_row(record, self.id, images, meta) for record, meta in zip(records, metas, strict=True)]

    def scorer(self) -> Scorer:
        """Caption average for VizWiz and Flickr30k, exact-match accuracy otherwise."""
        return CaptionScorer() if self.spec.is_caption else ExactMatchScorer()


@benchmark("ucit")
class UCIT(Benchmark):
    """UCIT's six tasks in their standard order (ImageNet-R, ArxivQA, VizWiz, IconQA, CLEVR, Flickr30k)."""

    Config: ClassVar[type[BenchmarkConfig]] = UCITConfig

    def __init__(self, config: BenchmarkConfig) -> None:
        if not isinstance(config, UCITConfig):
            config = UCITConfig(**config.model_dump())
        super().__init__(config)
        self._tasks = tuple(UCITTask(self.registry_name, spec, config) for spec in UCIT_TASKS)

    def tasks(self) -> Sequence[Task]:
        """The six tasks in UCIT's order."""
        return self._tasks
