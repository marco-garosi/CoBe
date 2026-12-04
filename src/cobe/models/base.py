"""The MLLM protocol: what CL methods, transfer methods and the evaluator need from a model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn

from cobe.data.rows import Prediction, Row

Encoding = dict[str, Tensor]

GenerateHook = Callable[[Sequence[Row], Encoding], None]


class MLLMConfig(BaseModel):
    """Base configuration of a model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    checkpoint: str
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    attn_implementation: str = "sdpa"


class GenerationConfig(BaseModel):
    """Decoding settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_new_tokens: int = 128
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int | None = None
    return_logprobs: bool = False
    response_prefix: str = ""
    stop: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LayerHandle:
    """A decoder block of the language model and its index (adapters attach through these)."""

    index: int
    module: nn.Module


class MLLM(ABC):
    """A multimodal LLM family."""

    Config: ClassVar[type[MLLMConfig]] = MLLMConfig
    registry_name: ClassVar[str]

    def __init__(self, config: MLLMConfig, device: torch.device | str = "cpu") -> None:
        self.config = config
        self.device = torch.device(device)

    @property
    @abstractmethod
    def model(self) -> nn.Module:
        """The underlying network (loaded lazily on first access or by :meth:`load`)."""

    @abstractmethod
    def load(self) -> None:
        """Load weights and processor onto ``self.device`` (idempotent)."""

    @abstractmethod
    def encode_train(self, row: Row) -> Encoding:
        """Encode a training row: prompt + every assistant turn, labels only on assistant tokens and turn ends."""

    @abstractmethod
    def encode_prompt(self, row: Row) -> Encoding:
        """Encode a row's first user turn with the generation prompt appended (for generation / scoring)."""

    @abstractmethod
    def collate(self, items: Sequence[Encoding]) -> Encoding:
        """Pad and stack encodings into a batch (the family's padding side and pad id)."""

    def forward(self, batch: Encoding) -> Tensor:
        """Return the logits ``Float[Tensor, "batch seq vocab"]`` of a batch (no loss)."""
        out = self.model(**{k: v.to(self.device) for k, v in batch.items() if k != "labels"})
        logits: Tensor = out.logits
        return logits

    @abstractmethod
    def generate(self, rows: Sequence[Row], config: GenerationConfig) -> list[Prediction]:
        """Answer the first user turn of each row (one batch; the caller chooses the batch size)."""

    @abstractmethod
    def decoder_layers(self) -> Sequence[LayerHandle]:
        """The language model's decoder blocks, in order."""

    @property
    @abstractmethod
    def hidden_size(self) -> int:
        """Width of the language model's hidden states."""

    @property
    def name(self) -> str:
        """Short display name (registry name + checkpoint basename)."""
        return f"{self.registry_name}:{Path(self.config.checkpoint).name}"

    def add_generate_hook(self, hook: GenerateHook) -> Callable[[], None]:
        """Register a hook that ``generate`` calls before decoding; returns a function that removes it."""
        hooks: list[GenerateHook] = self.__dict__.setdefault("_generate_hooks", [])
        hooks.append(hook)

        def remove() -> None:
            if hook in hooks:
                hooks.remove(hook)

        return remove

    def run_generate_hooks(self, rows: Sequence[Row], batch: Encoding) -> None:
        """Call the registered generate hooks (implementations of ``generate`` call this once per batch)."""
        for hook in list(self.__dict__.get("_generate_hooks", [])):
            hook(rows, batch)
