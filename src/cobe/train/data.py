"""Training rows as a torch dataset: each item is the model's training encoding of one row."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image
from torch.utils.data import DataLoader, Dataset

from cobe.data.rows import Row
from cobe.models.base import MLLM, Encoding


@dataclass(slots=True)
class TrainItem:
    """One encoded training row."""

    index: int
    encoding: Encoding
    image: Image.Image | None
    question: str


def read_image(path: str) -> Image.Image:
    """Open an image as RGB."""
    with Image.open(path) as im:
        return im.convert("RGB")


class RowDataset(Dataset[TrainItem]):
    """Rows encoded for training by an MLLM."""

    def __init__(self, model: MLLM, rows: Sequence[Row], with_images: bool = False) -> None:
        self.model = model
        self.rows = list(rows)
        self.with_images = with_images

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> TrainItem:
        row = self.rows[index]
        image = read_image(str(row.image)) if self.with_images and row.image is not None else None
        return TrainItem(index=index, encoding=self.model.encode_train(row), image=image, question=row.question.strip())


def _identity(items: list[TrainItem]) -> list[TrainItem]:
    return items


def batch_loader(dataset: RowDataset, batches: Sequence[Sequence[int]], num_workers: int) -> Iterator[list[TrainItem]]:
    """Iterate over the given batches of the dataset (each a list of row indices), encoded by ``num_workers`` workers.
    """
    loader: DataLoader[Any] = DataLoader(
        dataset, batch_sampler=[list(b) for b in batches], num_workers=num_workers, collate_fn=_identity
    )
    return iter(loader)


def rows_digest(rows: Sequence[Row]) -> str:
    """A short content hash of training rows (what a resume stamp records as the training data)."""
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps(row.to_json(), sort_keys=True, ensure_ascii=False).encode())
        h.update(b"\n")
    return h.hexdigest()[:16]
