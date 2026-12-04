from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from torch import nn

from cobe.data.rows import Row
from cobe.models.base import Encoding, MLLMConfig
from cobe.models.common import DTYPES, TransformersMLLM, read_image
from cobe.models.llava_1_5.checkpoint import (
    detect_layout,
    has_tower_weights,
    image_token_id,
    iter_weight_files,
    load_hf,
    load_original,
)
from cobe.models.llava_1_5.conversation import (
    IMAGE_MARKER,
    IMAGE_TAG,
    generation_prompt,
    image_token_ids,
    preprocess_v1,
)
from cobe.models.llava_1_5.image import llava_pixels
from cobe.models.llava_1_5.tokenizer import LlavaTokenizer
from cobe.registry import ModelId, mllm
from cobe.typing import IGNORE_INDEX

logger = logging.getLogger(__name__)

FFN = ("gate_proj", "up_proj", "down_proj")


class Llava15Config(MLLMConfig):
    """Configuration of LLaVA-1.5."""

    attn_implementation: str = "eager"
    layout: Literal["auto", "original", "hf"] = "auto"
    vision_tower: str | None = None
    tokenizer: str | None = None
    model_max_length: int = 2048
    image_tokens: int = 576
    local_files_only: bool = False


def resolve_file(source: str, filename: str, local_files_only: bool) -> Path:
    """``<source>/<filename>`` for a directory, else the file downloaded from the Hub repo ``source``."""
    path = Path(source)
    if path.is_dir():
        return path / filename
    return Path(hf_hub_download(source, filename, local_files_only=local_files_only))


def resolve_dir(source: str, local_files_only: bool, patterns: Sequence[str]) -> Path:
    """A local directory for ``source`` (downloaded from the Hub, restricted to ``patterns``, if needed)."""
    path = Path(source)
    if path.is_dir():
        return path
    return Path(snapshot_download(source, allow_patterns=list(patterns), local_files_only=local_files_only))


@mllm(
    "llava-1.5",
    ids=[
        ModelId(
            "llava-1.5-7b",
            "liuhaotian/llava-v1.5-7b",
            tokenizer="llama",
            title="LLaVA-1.5 7B",
        )
    ],
)
class Llava15(TransformersMLLM):
    Config: ClassVar[type[MLLMConfig]] = Llava15Config
    IMAGE_KEYS: ClassVar[tuple[str, ...]] = ("pixel_values",)
    PROJECTOR: ClassVar[str] = "model.multi_modal_projector"
    VISION_TOWER: ClassVar[str] = "model.vision_tower"

    config: Llava15Config

    @cached_property
    def checkpoint_config(self) -> dict[str, Any]:
        """The checkpoint's ``config.json``."""
        path = resolve_file(self.config.checkpoint, "config.json", self.config.local_files_only)
        config: dict[str, Any] = json.loads(path.read_text())
        return config

    @cached_property
    def layout(self) -> Literal["original", "hf"]:
        """The checkpoint layout (configured, or detected from ``config.json``)."""
        if self.config.layout != "auto":
            return self.config.layout
        return detect_layout(self.checkpoint_config)

    @cached_property
    def tokenizer(self) -> LlavaTokenizer:
        if self.config.tokenizer:
            return LlavaTokenizer(self.config.tokenizer)
        return LlavaTokenizer(resolve_file(self.config.checkpoint, "tokenizer.model", self.config.local_files_only))

    @cached_property
    def image_token_id(self) -> int:
        """Id of image-feature positions in ``input_ids`` (32000 for both layouts of LLaVA-1.5-7B)."""
        return image_token_id(self.checkpoint_config)

    def load_network(self) -> nn.Module:
        """Load the checkpoint in its layout (see :mod:`cobe.models.llava_1_5.checkpoint`)."""
        dtype = DTYPES[self.config.dtype]
        if self.layout == "hf":
            return load_hf(self.config.checkpoint, dtype, self.config.attn_implementation, self.config.local_files_only)
        directory = resolve_dir(
            self.config.checkpoint, self.config.local_files_only, ["*.json", "*.bin", "*.safetensors", "*.model"]
        )
        source = self.config.vision_tower or self.checkpoint_config.get("mm_vision_tower")
        vision_config = self._vision_config(None if source is None else str(source))
        vision_files = None
        if not has_tower_weights(iter_weight_files(directory)):
            if not source:
                msg = "no vision-tower weights in the checkpoint and no vision_tower configured"
                raise ValueError(msg)
            patterns = ["config.json", "*.safetensors", "pytorch_model.bin"]
            vision_files = iter_weight_files(resolve_dir(str(source), self.config.local_files_only, patterns))
        model = load_original(directory, vision_files, vision_config, dtype, self.config.attn_implementation)
        vision_cfg: Any = cast(Any, model).config.vision_config
        n = int(vision_cfg.image_size // vision_cfg.patch_size) ** 2
        if n != self.config.image_tokens:
            msg = f"the vision tower yields {n} image features, the config says image_tokens={self.config.image_tokens}"
            raise ValueError(msg)
        return model

    def _vision_config(self, source: str | None) -> dict[str, Any] | None:
        """The CLIP checkpoint's vision configuration, or ``None`` (CLIP ViT-L/14-336's) when it cannot be read."""
        if source is None:
            return None
        try:
            path = resolve_file(source, "config.json", self.config.local_files_only)
            clip: dict[str, Any] = json.loads(path.read_text())
        except Exception:
            logger.warning("no config.json for the vision tower %s: using CLIP ViT-L/14-336's configuration", source)
            return None
        vision: dict[str, Any] = clip.get("vision_config", clip)
        return vision

    @property
    def end_id(self) -> int:
        """``</s>``."""
        return LlavaTokenizer.eos_id

    @property
    def pad_id(self) -> int:
        """``<unk>``."""
        return LlavaTokenizer.unk_id

    def decode(self, token_ids: Sequence[int], strip: bool = True) -> str:
        text = self.tokenizer.decode(token_ids)
        return text.strip() if strip else text

    def _expand(self, ids: list[int], labels: list[int] | None) -> tuple[list[int], list[int] | None]:
        """Replace each image marker by ``image_tokens`` placeholder ids (labels ``IGNORE_INDEX`` there)."""
        out_ids: list[int] = []
        out_labels: list[int] | None = [] if labels is not None else None
        for k, token in enumerate(ids):
            if token == IMAGE_MARKER:
                out_ids.extend([self.image_token_id] * self.config.image_tokens)
                if out_labels is not None:
                    out_labels.extend([IGNORE_INDEX] * self.config.image_tokens)
            else:
                out_ids.append(token)
                if out_labels is not None and labels is not None:
                    out_labels.append(labels[k])
        return out_ids, out_labels

    def _pixels(self, row: Row) -> torch.Tensor | None:
        return None if row.image is None else llava_pixels(read_image(row.image)).unsqueeze(0)

    def encode_prompt(self, row: Row) -> Encoding:
        """The evaluation prompt: ``vicuna_v1``, the image tag and a newline, the question, ``"ASSISTANT:"``."""
        return self.encode_generation(row)

    def encode_generation(self, row: Row, response_prefix: str = "") -> Encoding:
        """:meth:`encode_prompt`, the reply starting with ``response_prefix``."""
        has_image = row.image is not None
        prompt = generation_prompt(row.question.replace(IMAGE_TAG, ""), has_image)
        if response_prefix:
            prompt += " " + response_prefix
        ids, _ = self._expand(image_token_ids(prompt, self.tokenizer.encode_infer, LlavaTokenizer.bos_id), None)
        input_ids = torch.tensor(ids, dtype=torch.long)
        out: Encoding = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
        pixels = self._pixels(row)
        if pixels is not None:
            out["pixel_values"] = pixels
        return out

    def encode_train(self, row: Row) -> Encoding:
        has_image = row.image is not None
        tok = self.tokenizer
        result = preprocess_v1(
            row.turns,
            has_image=has_image,
            encode=tok.encode_train,
            bos_id=tok.bos_id,
            pad_id=tok.pad_id,
            model_max_length=self.config.model_max_length,
        )
        ids = result.input_ids[: self.config.model_max_length]
        labels = result.labels[: self.config.model_max_length]
        keep = [k for k, token in enumerate(ids) if token != tok.pad_id]
        if len(keep) != len(ids):
            ids, labels = [ids[k] for k in keep], [labels[k] for k in keep]
        expanded, expanded_labels = self._expand(ids, labels)
        assert expanded_labels is not None
        n = self.config.model_max_length
        input_ids = torch.tensor(expanded[:n], dtype=torch.long)
        out: Encoding = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": torch.tensor(expanded_labels[:n], dtype=torch.long),
        }
        pixels = self._pixels(row)
        if pixels is not None and int(input_ids.eq(self.image_token_id).sum()) == self.config.image_tokens:
            out["pixel_values"] = pixels
        return out

    def ffn_modules(self, layers: Sequence[int] | None = None) -> list[str]:
        """Qualified names of the language model's ``gate_proj`` / ``up_proj`` / ``down_proj`` modules."""
        return self.layer_modules(FFN, layers)
