"""Shared type aliases: JSON values and tensor annotations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias

from jaxtyping import Bool, Float, Int
from torch import Tensor

JSONScalar: TypeAlias = str | int | float | bool | None
JSON: TypeAlias = JSONScalar | Sequence["JSON"] | Mapping[str, "JSON"]

TokenIds: TypeAlias = Int[Tensor, "batch seq"]
AttentionMask: TypeAlias = Int[Tensor, "batch seq"] | Bool[Tensor, "batch seq"]
Labels: TypeAlias = Int[Tensor, "batch seq"]
Logits: TypeAlias = Float[Tensor, "batch seq vocab"]
Hidden: TypeAlias = Float[Tensor, "batch seq hidden"]
TokenLogProbs: TypeAlias = Float[Tensor, " gen"]

IGNORE_INDEX = -100

__all__ = [
    "IGNORE_INDEX",
    "JSON",
    "AttentionMask",
    "Bool",
    "Float",
    "Hidden",
    "Int",
    "JSONScalar",
    "Labels",
    "Logits",
    "Tensor",
    "TokenIds",
    "TokenLogProbs",
]
