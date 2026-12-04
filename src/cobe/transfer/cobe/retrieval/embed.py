"""DINOv2 image embeddings and the on-disk layout of an embedded pool."""

from __future__ import annotations

import io
import logging
import tarfile
from collections import defaultdict

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from typing import cast
import numpy as np
import torch
from jaxtyping import Bool, Float, Int
from PIL import Image
from torch import Tensor, nn
from transformers import AutoImageProcessor, AutoModel

from cobe.paths import resolve_checkpoint

logger = logging.getLogger(__name__)

SHARD_SIZE = 10000


def shard_of(key: int) -> int:
    """Shard number of a pool key."""
    return int(key) // SHARD_SIZE


def member_name(key: int) -> str:
    """Tar member (and extracted file) name of a pool key."""
    return f"{int(key):09d}.jpg"


def pool_image_path(root: Path, key: int) -> Path:
    """Where an extracted pool image lives under ``root`` (``<shard:05d>/<key:09d>.jpg``)."""
    return root / f"{shard_of(key):05d}" / member_name(key)


class ImageEncoder(nn.Module):
    """A DINOv2-style encoder returning the CLS embedding of preprocessed images."""

    def __init__(self, name: str, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.device = torch.device(device)
        local = resolve_checkpoint(name)
        self.inner = AutoModel.from_pretrained(local).eval().to(self.device)
        self.processor = AutoImageProcessor.from_pretrained(local, backend="pil")
        self.dim = int(self.inner.config.hidden_size)
        bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.autocast_dtype = torch.bfloat16 if bf16 else torch.float32

    def preprocess(self, image: Image.Image) -> Float[Tensor, "1 3 height width"]:
        """Resize, crop and normalise one image as the encoder's processor does."""
        pixel_values: Tensor = self.processor(image.convert("RGB"), return_tensors="pt").pixel_values
        return pixel_values

    @torch.no_grad()
    def forward(self, pixel_values: Float[Tensor, "batch 3 height width"]) -> Float[Tensor, "batch dim"]:
        """Return the (unnormalised) float32 CLS embeddings of a batch."""
        x = pixel_values.to(self.device)
        if self.device.type == "cpu":
            return cast(Tensor, self.inner(pixel_values=x).pooler_output.float())
        with torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
            return cast(Tensor, self.inner(pixel_values=x).pooler_output.float())

    def embed(self, pixel_values: Float[Tensor, "batch 3 height width"]) -> Float[np.ndarray, "batch dim"]:
        """Return L2-normalised float32 embeddings as a numpy array."""
        e = self(pixel_values)
        normed: np.ndarray = (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()
        return normed


class _ImageItems(torch.utils.data.Dataset[tuple[Tensor, int] | None]):
    """Items are file paths or ``(name, bytes)`` pairs; unreadable images yield ``None``."""

    def __init__(self, items: Sequence[Path | tuple[object, bytes]], encoder: ImageEncoder) -> None:
        self.items = items
        self.processor = encoder.processor

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[Tensor, int] | None:
        item = self.items[i]
        try:
            image = Image.open(io.BytesIO(item[1])) if isinstance(item, tuple) else Image.open(item)
            pixel_values: Tensor = self.processor(image.convert("RGB"), return_tensors="pt").pixel_values
        except Exception:
            return None
        return pixel_values, i


def _collate(batch: list[tuple[Tensor, int] | None]) -> tuple[Tensor, Tensor] | None:
    kept = [b for b in batch if b is not None]
    if not kept:
        return None
    return torch.cat([b[0] for b in kept]), torch.tensor([b[1] for b in kept])


def embed_items(
    encoder: ImageEncoder,
    items: Sequence[Path | tuple[object, bytes]],
    *,
    batch_size: int,
    workers: int,
) -> tuple[Float[np.ndarray, "n dim"], Bool[np.ndarray, " n"]]:
    """Embed images (paths or in-memory bytes); return float32 normalised embeddings and the readable mask."""
    out = np.zeros((len(items), encoder.dim), np.float32)
    ok = np.zeros(len(items), bool)
    loader = torch.utils.data.DataLoader(
        _ImageItems(items, encoder), batch_size=batch_size, num_workers=workers, collate_fn=_collate
    )
    for batch in loader:
        if batch is None:
            continue
        pixels, index = batch
        out[index.numpy()] = encoder.embed(pixels)
        ok[index.numpy()] = True
    return out, ok


def iter_tar_images(tar_path: Path) -> Iterator[tuple[int, bytes]]:
    """Yield ``(key, jpeg bytes)`` for every ``<key>.jpg`` member of a webdataset shard, in member order."""
    with tarfile.open(tar_path) as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".jpg"):
                continue
            stem = Path(member.name).name[: -len(".jpg")]
            if not stem.isdigit():
                continue
            handle = tf.extractfile(member)
            if handle is not None:
                yield int(stem), handle.read()


def pool_shards(root: Path) -> list[Path]:
    """The webdataset shards of a pool, in numeric order."""
    return sorted(root.glob("*.tar"), key=lambda p: int(p.stem) if p.stem.isdigit() else -1)


def write_pool_part(
    out_dir: Path, part: int, embeddings: Float[np.ndarray, "n dim"], keys: Int[np.ndarray, " n"]
) -> None:
    """Write one part of a pool layout (``img_emb/img_emb_<part>.npy`` float16, ``keys/keys_<part>.npy``)."""
    (out_dir / "img_emb").mkdir(parents=True, exist_ok=True)
    (out_dir / "keys").mkdir(parents=True, exist_ok=True)
    tmp_e = out_dir / "img_emb" / f".img_emb_{part}.tmp.npy"
    tmp_k = out_dir / "keys" / f".keys_{part}.tmp.npy"
    np.save(tmp_e, embeddings.astype(np.float16))
    np.save(tmp_k, keys.astype(np.int64))
    tmp_k.replace(out_dir / "keys" / f"keys_{part}.npy")
    tmp_e.replace(out_dir / "img_emb" / f"img_emb_{part}.npy")


def _part_number(path: Path) -> int:
    return int(path.stem.rsplit("_", 1)[1])


def _keys_of_part(pool_dir: Path, part: str) -> Int[np.ndarray, " n"]:
    npy = pool_dir / "keys" / f"keys_{part}.npy"
    keys: np.ndarray = np.load(npy).astype(np.int64)
    return keys


@dataclass
class PoolLayout:
    """The embedded union of one or more pools, rows concatenated in pool order."""

    mats: list[np.ndarray]
    keys: Int[np.ndarray, " rows"]

    def __post_init__(self) -> None:
        self._sorted: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    @property
    def dim(self) -> int:
        """Embedding width."""
        return int(self.mats[0].shape[1])

    def vectors(self, wanted: Sequence[int] | np.ndarray) -> Float[np.ndarray, "n dim"]:
        """float32 embeddings of the wanted keys; keys absent from the pool give NaN rows."""
        if self._sorted is None:
            order = np.argsort(self.keys, kind="stable")
            starts = np.cumsum([0] + [m.shape[0] for m in self.mats])
            self._sorted = (self.keys[order], order, starts)
        sorted_keys, order, starts = self._sorted
        want = np.asarray(wanted, np.int64)
        pos = np.clip(np.searchsorted(sorted_keys, want), 0, len(order) - 1)
        found = sorted_keys[pos] == want
        rows = order[pos]
        out = np.full((len(want), self.dim), np.nan, np.float32)
        for f, m in enumerate(self.mats):
            sel = found & (rows >= starts[f]) & (rows < starts[f + 1])
            if sel.any():
                local = rows[sel] - starts[f]
                srt = np.argsort(local)
                out[np.flatnonzero(sel)[srt]] = np.asarray(m[np.sort(local)], np.float32)
        return out


def load_pool_layout(pool_dirs: Sequence[Path]) -> PoolLayout:
    """Memory-map the embedding files of several pools (in the given order) and read their keys."""
    mats: list[np.ndarray] = []
    keys: list[np.ndarray] = []
    for pool_dir in pool_dirs:
        files = sorted((pool_dir / "img_emb").glob("img_emb_*.npy"), key=_part_number)
        if not files:
            msg = f"no embeddings under {pool_dir / 'img_emb'}"
            raise FileNotFoundError(msg)
        for path in files:
            mat = np.load(path, mmap_mode="r")
            part_keys = _keys_of_part(pool_dir, path.stem.rsplit("_", 1)[1])
            if len(part_keys) != mat.shape[0]:
                msg = f"{path}: {mat.shape[0]} embeddings but {len(part_keys)} keys"
                raise ValueError(msg)
            mats.append(mat)
            keys.append(part_keys)
    return PoolLayout(mats=mats, keys=np.concatenate(keys))


def _shard_tar(roots: Sequence[Path], shard: int) -> Path:
    for root in roots:
        path = root / f"{shard:05d}.tar"
        if path.exists():
            return path
    msg = f"no shard {shard:05d}.tar under {[str(r) for r in roots]}"
    raise FileNotFoundError(msg)


def tar_members(roots: Sequence[Path], keys: Iterable[int]) -> dict[int, bytes]:
    """``{key: jpeg bytes}`` for pool keys, read from the shard ``key // 10000`` of whichever pool holds it."""
    by_shard: dict[int, set[str]] = defaultdict(set)
    for key in keys:
        by_shard[shard_of(key)].add(member_name(key))
    out: dict[int, bytes] = {}
    for shard, names in by_shard.items():
        with tarfile.open(_shard_tar(roots, shard)) as tf:
            for member in tf:
                if member.name in names:
                    handle = tf.extractfile(member)
                    if handle is not None:
                        out[int(member.name[:-4])] = handle.read()
    return out


def extract_images(roots: Sequence[Path], keys: Iterable[int], dest: Path) -> int:
    """Extract pool images to ``dest/<shard:05d>/<key:09d>.jpg``; return how many files were written."""
    by_shard: dict[int, set[str]] = defaultdict(set)
    for key in keys:
        by_shard[shard_of(key)].add(member_name(key))
    written = 0
    for shard, names in sorted(by_shard.items()):
        out_dir = dest / f"{shard:05d}"
        todo = {n for n in names if not (out_dir / n).exists()}
        if not todo:
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(_shard_tar(roots, shard)) as tf:
            for member in tf:
                if member.name in todo:
                    handle = tf.extractfile(member)
                    if handle is not None:
                        (out_dir / member.name).write_bytes(handle.read())
                        written += 1
    return written
