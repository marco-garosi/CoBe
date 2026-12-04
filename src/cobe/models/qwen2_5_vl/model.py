"""Qwen2.5-VL (``@mllm("qwen2.5-vl")``): the generic chat-template class plus the family's quirks."""

from __future__ import annotations

from typing import Any, ClassVar

from transformers import Qwen2_5_VLForConditionalGeneration

from cobe.models.base import MLLMConfig
from cobe.models.hf.model import HFMLLM, HFConfig
from cobe.registry import ModelId, mllm


class Qwen25VLConfig(HFConfig):
    """Configuration of a Qwen2.5-VL model."""

    max_image_tokens: int = 1280
    end_token: str | None = "<|im_end|>"
    attn_implementation: str = "auto"


@mllm(
    "qwen2.5-vl",
    ids=[
        ModelId(
            "qwen2.5-vl-7b",
            "Qwen/Qwen2.5-VL-7B-Instruct",
            tokenizer="qwen2",
            title="Qwen2.5-VL 7B",
        )
    ],
)
class Qwen25VL(HFMLLM):
    Config: ClassVar[type[MLLMConfig]] = Qwen25VLConfig
    MODEL_CLASS: ClassVar[Any] = Qwen2_5_VLForConditionalGeneration
    TOKEN_SIDE: ClassVar[int] = 28
    PROJECTOR: ClassVar[str | None] = "model.visual.merger"

    config: Qwen25VLConfig

    @property
    def max_pixels(self) -> int:
        """The pixel cap that bounds an image to ``max_image_tokens`` tokens."""
        return int(self.config.max_image_tokens) * self.TOKEN_SIDE**2

    def processor_kwargs(self) -> dict[str, Any]:
        """``AutoProcessor`` arguments with the pixel cap."""
        kwargs = super().processor_kwargs()
        kwargs.setdefault("max_pixels", self.max_pixels)
        return kwargs

    def configure_processor(self, processor: Any) -> None:
        """Set the cap on the image processor too (transformers 5 keeps it in ``size["longest_edge"]``)."""
        image_processor = processor.image_processor
        if hasattr(image_processor, "max_pixels"):
            image_processor.max_pixels = self.max_pixels
        size = getattr(image_processor, "size", None)
        if size is not None and "longest_edge" in size:
            size["longest_edge"] = self.max_pixels
