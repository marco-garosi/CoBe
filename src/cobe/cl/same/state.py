from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from cobe.cl.same.layers import CARRY_MARKERS, SameLinear
from cobe.cl.same.prototypes import PROTOTYPE_KEYS, Prototypes

WEIGHTS_FILE, CONFIG_FILE, STATE_FILE = "same_weights.safetensors", "same_config.json", "same_state.pt"
EVENTS_PREFIX = "same_events"


@dataclass
class SameSnapshot:
    """A SAME state as the task directory stores it (CPU tensors in their saved dtypes)."""

    task: int
    same: dict[str, Any]
    weights: dict[str, Tensor]
    carry: dict[str, Tensor]
    prototypes: dict[str, list[Tensor]]
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def expert_num(self) -> int:
        """Number of experts."""
        return int(self.same["expert_num"])


def weights_state(layers: Mapping[str, SameLinear], dtype: torch.dtype = torch.float32) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for name, m in layers.items():
        for i, a in enumerate(m.lora_A):
            out[f"{name}.lora_A.{i}"] = a.detach().to(dtype).cpu().contiguous()
        for i, b in enumerate(m.lora_B):
            out[f"{name}.lora_B.{i}"] = b.detach().to(dtype).cpu().contiguous()
        out[f"{name}.lora_router"] = m.lora_router.detach().to(dtype).cpu().contiguous()
    return out


def weight_keys(layers: Mapping[str, SameLinear]) -> set[str]:
    """The key names :func:`weights_state` writes."""
    keys: set[str] = set()
    for name, m in layers.items():
        keys.update(f"{name}.lora_A.{i}" for i in range(len(m.lora_A)))
        keys.update(f"{name}.lora_B.{i}" for i in range(len(m.lora_B)))
        keys.add(f"{name}.lora_router")
    return keys


def carry_state(layers: Mapping[str, SameLinear]) -> dict[str, Tensor]:
    """PRISM's carry-over buffers (what ``save_extra_state`` writes), cloned to the CPU in their current dtype."""
    return {f"{name}.{b}": getattr(m, b).detach().cpu().clone() for name, m in layers.items() for b in CARRY_MARKERS}


def snapshot(
    layers: Mapping[str, SameLinear],
    prototypes: Prototypes,
    task: int,
    same: Mapping[str, Any],
    *,
    weights_dtype: torch.dtype = torch.bfloat16,
    info: Mapping[str, Any] | None = None,
) -> SameSnapshot:
    """End of a task: the covariance snapshot (current -> previous) in every layer, then the state to save."""
    for m in layers.values():
        m.save_task_covariance_snapshot()
    record = dict(info or {})
    record["cov_prev_valid_layers"] = sum(int(bool(m.cov_prev_valid.item())) for m in layers.values())
    record["weights_dtype"] = str(weights_dtype).replace("torch.", "")
    return SameSnapshot(
        task=int(task),
        same=dict(same),
        weights=weights_state(layers, weights_dtype),
        carry=carry_state(layers),
        prototypes=prototypes.state(),
        info=record,
    )


def write_snapshot(directory: Path, snap: SameSnapshot) -> None:
    """Write the three files; ``same_config.json`` last and atomically."""
    directory.mkdir(parents=True, exist_ok=True)
    save_file(snap.weights, str(directory / WEIGHTS_FILE))
    torch.save({"carry": snap.carry, "prototypes": snap.prototypes}, directory / STATE_FILE)
    config = {**snap.info, "task": snap.task, "same": snap.same}
    tmp = directory / (CONFIG_FILE + ".tmp")
    tmp.write_text(json.dumps(config, indent=2) + "\n")
    tmp.replace(directory / CONFIG_FILE)


def read_snapshot(directory: Path) -> SameSnapshot:
    config = json.loads((directory / CONFIG_FILE).read_text())
    weights = load_file(str(directory / WEIGHTS_FILE))
    blob = torch.load(directory / STATE_FILE, map_location="cpu", weights_only=False)
    info = {k: v for k, v in config.items() if k not in ("task", "same")}
    return SameSnapshot(
        task=int(config["task"]),
        same=dict(config["same"]),
        weights=dict(weights),
        carry=dict(blob["carry"]),
        prototypes={k: list(blob["prototypes"][k]) for k in PROTOTYPE_KEYS},
        info=info,
    )


@torch.no_grad()
def apply_snapshot(layers: Mapping[str, SameLinear], prototypes: Prototypes | None, snap: SameSnapshot) -> None:
    """Load a snapshot into freshly attached layers."""
    expected = weight_keys(layers)
    if set(snap.weights) != expected:
        missing, extra = sorted(expected - set(snap.weights))[:3], sorted(set(snap.weights) - expected)[:3]
        msg = f"SAME state does not match this model (missing {missing}, unexpected {extra})"
        raise ValueError(msg)
    for name, m in layers.items():
        for i, a in enumerate(m.lora_A):
            a.copy_(snap.weights[f"{name}.lora_A.{i}"].to(a.dtype))
        for i, b in enumerate(m.lora_B):
            b.copy_(snap.weights[f"{name}.lora_B.{i}"].to(b.dtype))
        m.lora_router.copy_(snap.weights[f"{name}.lora_router"].to(m.lora_router.dtype))
    for name, m in layers.items():
        for b in CARRY_MARKERS:
            src = snap.carry[f"{name}.{b}"]
            cur = getattr(m, b)
            dtype = src.dtype if b == "cov_prev_valid" else cur.dtype
            setattr(m, b, src.to(device=cur.device, dtype=dtype).clone())
    if not any(bool(m.cov_prev_valid.item()) for m in layers.values()):
        msg = f"SAME state of task {snap.task} loaded but cov_prev_valid is all False"
        raise RuntimeError(msg)
    if prototypes is not None:
        prototypes.load(snap.prototypes)
