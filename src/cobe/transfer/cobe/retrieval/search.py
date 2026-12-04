"""Exact nearest-neighbour search over an embedded pool (fp16 products, running top-k merge)."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from jaxtyping import Float, Int

logger = logging.getLogger(__name__)


TIE_TOLERANCE = 1e-3


def default_device() -> torch.device:
    """CUDA when available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def exact_search(
    queries: Float[np.ndarray, "q dim"],
    mats: Sequence[np.ndarray],
    k: int,
    *,
    device: torch.device | str | None = None,
    q_tile: int = 2048,
    p_chunk: int = 1 << 21,
) -> tuple[Float[np.ndarray, "q k"], Int[np.ndarray, "q k"]]:
    """Exact top-``k`` cosine over every pool row."""
    dev = torch.device(device) if device is not None else default_device()
    q = torch.from_numpy(np.ascontiguousarray(queries)).half().to(dev)
    best_s = torch.full((len(q), k), -2.0, device=dev)
    best_i = torch.full((len(q), k), -1, dtype=torch.long, device=dev)
    offset = 0
    for m in mats:
        for a in range(0, m.shape[0], p_chunk):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
                p = torch.from_numpy(np.ascontiguousarray(m[a : a + p_chunk])).to(dev)
            kk = min(k, p.shape[0])
            for qa in range(0, len(q), q_tile):
                s, i = torch.topk(q[qa : qa + q_tile] @ p.T, kk, dim=1)
                cs = torch.cat([best_s[qa : qa + q_tile], s.float()], 1)
                ci = torch.cat([best_i[qa : qa + q_tile], i + offset + a], 1)
                top = torch.topk(cs, k, dim=1)
                best_s[qa : qa + q_tile] = top.values
                best_i[qa : qa + q_tile] = torch.gather(ci, 1, top.indices)
            del p
        offset += m.shape[0]
    sims: np.ndarray = best_s.cpu().numpy()
    rows: np.ndarray = best_i.cpu().numpy()
    return sims, rows


@torch.no_grad()
def brute_force_check(
    queries: Float[np.ndarray, "q dim"],
    mats: Sequence[np.ndarray],
    sims: Float[np.ndarray, "q k"],
    rows: Int[np.ndarray, "q k"],
    *,
    n: int = 48,
    k: int = 10,
    seed: int = 0,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Compare the fp16 search with an fp32 brute force on sampled queries; raise if they disagree."""
    dev = torch.device(device) if device is not None else default_device()
    sel = np.random.default_rng(seed).choice(len(queries), min(n, len(queries)), replace=False)
    q = torch.from_numpy(np.ascontiguousarray(queries[sel], np.float32)).to(dev)
    s_all, i_all, offset = [], [], 0
    chunk = 1 << 20
    for m in mats:
        for a in range(0, m.shape[0], chunk):
            block = torch.from_numpy(np.asarray(m[a : a + chunk], np.float32)).to(dev)
            s, i = torch.topk(q @ block.T, min(k, chunk, m.shape[0] - a), dim=1)
            s_all.append(s)
            i_all.append(i + offset + a)
        offset += m.shape[0]
    kk = min(k, rows.shape[1])
    s, top = torch.topk(torch.cat(s_all, 1), kk, dim=1)
    exact_rows = torch.gather(torch.cat(i_all, 1), 1, top).cpu().numpy()
    starts = np.cumsum([0] + [m.shape[0] for m in mats])
    agree = []
    for j in range(len(sel)):
        exact = set(exact_rows[j].tolist())
        kth = float(s[j, -1])
        for row in rows[sel[j], :kk].tolist():
            if row in exact:
                agree.append(True)
                continue
            part = int(np.searchsorted(starts, row, side="right")) - 1
            vec = torch.from_numpy(np.asarray(mats[part][row - int(starts[part])], np.float32)).to(dev)
            agree.append(float(q[j] @ vec) >= kth - TIE_TOLERANCE)
    overlap = float(np.mean(agree))
    diff = float(np.abs(s.cpu().numpy() - sims[sel, :kk]).max())
    logger.info("brute-force check: top-%d overlap %.3f, max |cos fp16 - fp32| %.4f", kk, overlap, diff)
    if overlap < 0.95 or diff >= 5e-3:
        msg = f"fp16 search disagrees with the fp32 brute force (overlap {overlap:.3f}, max diff {diff:.4f})"
        raise RuntimeError(msg)
    return {"queries": len(sel), "top10_overlap": overlap, "max_abs_cos_diff": diff}


@torch.no_grad()
def nearest_other(
    emb: Float[np.ndarray, "n dim"], t: float, *, tile: int = 4096, device: torch.device | str | None = None
) -> tuple[Float[np.ndarray, " n"], Float[np.ndarray, " n"]]:
    """Cosine of each training image to its nearest other training image: raw, and among non-copies (cos <= t)."""
    dev = torch.device(device) if device is not None else default_device()
    x = torch.from_numpy(np.ascontiguousarray(emb, np.float32)).to(dev)
    raw = np.empty(len(emb), np.float32)
    noncopy = np.empty(len(emb), np.float32)
    for a in range(0, len(emb), tile):
        s = x[a : a + tile] @ x.T
        s[torch.arange(s.shape[0]), torch.arange(a, a + s.shape[0])] = -2.0
        raw[a : a + tile] = s.max(1).values.cpu().numpy()
        noncopy[a : a + tile] = s.masked_fill(s > t, -2.0).max(1).values.cpu().numpy()
    return raw, np.where(noncopy < -1, raw, noncopy)
