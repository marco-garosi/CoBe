"""Generic MLLM on transformers' ``AutoModelForImageTextToText`` + ``AutoProcessor`` + the checkpoint's chat template.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import cached_property
from typing import Any, ClassVar, cast

import torch
from pydantic import Field
from torch import Tensor, nn
from transformers import AutoModelForImageTextToText, AutoProcessor

from cobe.data.rows import Row
from cobe.models.base import Encoding, MLLMConfig
from cobe.models.common import DTYPES, TransformersMLLM, read_image
from cobe.registry import mllm
from cobe.typing import IGNORE_INDEX

logger = logging.getLogger(__name__)

TAIL_SENTINEL = "COBEANSWERSENTINEL"

__all__ = ["HFMLLM", "TAIL_SENTINEL", "HFConfig"]


class HFConfig(MLLMConfig):
    """Configuration of a chat-template MLLM loaded with transformers' auto classes."""

    processor: str | None = None
    end_token: str | None = None
    template_kwargs: dict[str, Any] = Field(default_factory=dict)
    text_kwargs: dict[str, Any] = Field(default_factory=dict)
    processor_kwargs: dict[str, Any] = Field(default_factory=dict)
    local_files_only: bool = False
    trust_remote_code: bool = False


@mllm("hf")
class HFMLLM(TransformersMLLM):
    """A chat-template MLLM on ``AutoModelForImageTextToText``."""

    Config: ClassVar[type[MLLMConfig]] = HFConfig
    IMAGE_KEYS: ClassVar[tuple[str, ...]] = ("pixel_values", "image_grid_thw", "image_position_ids", "image_sizes")
    TOKEN_TYPE_KEYS: ClassVar[tuple[str, ...]] = ("mm_token_type_ids", "token_type_ids")
    MODEL_CLASS: ClassVar[Any] = None
    NEST_IMAGES: ClassVar[bool] = False
    PROJECTOR: ClassVar[str | None] = None

    config: HFConfig

    def __init__(self, config: MLLMConfig, device: torch.device | str = "cpu") -> None:
        super().__init__(config, device)
        self._processor: Any = None

    @property
    def processor(self) -> Any:
        """The transformers processor (loaded on first access, without the weights)."""
        if self._processor is None:
            self._processor = self.load_processor()
        return self._processor

    @property
    def tokenizer(self) -> Any:
        """The processor's tokenizer."""
        return self.processor.tokenizer

    def load_processor(self) -> Any:
        """Load the processor (subclasses adjust :meth:`processor_kwargs` / :meth:`configure_processor`)."""
        source = self.config.processor or self.config.checkpoint
        processor = cast(Any, AutoProcessor).from_pretrained(
            source,
            local_files_only=self.config.local_files_only,
            trust_remote_code=self.config.trust_remote_code,
            **self.processor_kwargs(),
        )
        self.configure_processor(processor)
        return processor

    def processor_kwargs(self) -> dict[str, Any]:
        """Arguments of ``AutoProcessor.from_pretrained`` (the config's ``processor_kwargs``)."""
        return dict(self.config.processor_kwargs)

    def configure_processor(self, processor: Any) -> None:
        """Adjust a freshly loaded processor (no-op; subclasses set caps the loader may ignore)."""
        del processor

    def load_network(self) -> nn.Module:
        """:attr:`MODEL_CLASS` (or ``AutoModelForImageTextToText``) in the configured dtype and attention."""
        kwargs: dict[str, Any] = {"dtype": DTYPES[self.config.dtype], "local_files_only": self.config.local_files_only}
        if self.config.attn_implementation != "auto":
            kwargs["attn_implementation"] = self.config.attn_implementation
        cls: Any = self.MODEL_CLASS
        if cls is None:
            cls = AutoModelForImageTextToText
            kwargs["trust_remote_code"] = self.config.trust_remote_code
        model = cls.from_pretrained(self.config.checkpoint, **kwargs)
        return cast(nn.Module, model)

    @cached_property
    def end_token(self) -> str:
        """The token that ends an assistant turn (config, else read off the chat template)."""
        if self.config.end_token is not None:
            return self.config.end_token
        text = self.processor.apply_chat_template(
            [
                {"role": "user", "content": [{"type": "text", "text": "x"}]},
                {"role": "assistant", "content": [{"type": "text", "text": TAIL_SENTINEL}]},
            ],
            tokenize=False,
            **self.config.template_kwargs,
        )
        after = text[text.rfind(TAIL_SENTINEL) + len(TAIL_SENTINEL) :]
        ids = self.tokenizer(after, add_special_tokens=False).input_ids
        if not ids:
            msg = f"the chat template of {self.config.checkpoint} adds nothing after an assistant turn; set end_token"
            raise ValueError(msg)
        return str(self.tokenizer.convert_ids_to_tokens(int(ids[0])))

    @property
    def end_id(self) -> int:
        """Id of :attr:`end_token`."""
        token_id = self.tokenizer.convert_tokens_to_ids(self.end_token)
        unk = getattr(self.tokenizer, "unk_token_id", None)
        if token_id is None or (unk is not None and token_id == unk):
            msg = f"end token {self.end_token!r} is not in the tokenizer"
            raise ValueError(msg)
        return int(token_id)

    @property
    def pad_id(self) -> int:
        """The tokenizer's pad token (the end token when it has none)."""
        pad = self.tokenizer.pad_token_id
        return int(pad) if pad is not None else self.end_id

    def decode(self, token_ids: Sequence[int], strip: bool = True) -> str:
        """``tokenizer.decode(ids, skip_special_tokens=True)``, stripped by default."""
        text: str = self.tokenizer.decode(list(token_ids), skip_special_tokens=True)
        return text.strip() if strip else text

    def stop_kwargs(self, stops: Sequence[str], prompt_length: int) -> dict[str, Any]:
        """Transformers' ``stop_strings`` with the family's tokenizer."""
        del prompt_length
        return {"stop_strings": list(stops), "tokenizer": self.tokenizer}

    @staticmethod
    def clean_question(text: str) -> str:
        return text.replace("<image>", "").strip()

    def prompt_text(self, question: str, has_image: bool) -> str:
        """The rendered first user turn with the generation prompt (image first, then the question)."""
        content: list[dict[str, Any]] = [{"type": "image"}] if has_image else []
        content.append({"type": "text", "text": self.clean_question(question)})
        text: str = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            **self.config.template_kwargs,
        )
        return text

    def turn_tail(self, question: str) -> str:
        """Template text between the end token closing an answer and the next answer (next user turn + prompt)."""
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "x"}]},
            {"role": "assistant", "content": [{"type": "text", "text": TAIL_SENTINEL}]},
            {"role": "user", "content": [{"type": "text", "text": self.clean_question(question)}]},
        ]
        text: str = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self.config.template_kwargs
        )
        mark = TAIL_SENTINEL + self.end_token
        i = text.rfind(mark)
        if i < 0:
            msg = f"the chat template does not close an assistant turn with {self.end_token!r}: {text[-200:]!r}"
            raise ValueError(msg)
        return text[i + len(mark) :]

    def processor_inputs(self, texts: list[str], images: list[Any] | None, **kwargs: Any) -> dict[str, Tensor]:
        """``processor(text=..., images=...)`` with the family's tokenizer arguments (one image per text)."""
        if images is not None and self.NEST_IMAGES:
            if len(images) != len(texts):
                msg = f"{len(images)} images for {len(texts)} texts (one image per text)"
                raise ValueError(msg)
            images = [[image] for image in images]
        out = self.processor(text=texts, images=images, return_tensors="pt", **self.config.text_kwargs, **kwargs)
        return dict(out)

    def load_image(self, row: Row) -> Any:
        """The row's image as the processor expects it (an RGB PIL image), or ``None``."""
        return None if row.image is None else read_image(row.image)

    def encode_prompt(self, row: Row) -> Encoding:
        """Processor outputs of the row's first question with the generation prompt (unbatched)."""
        return self.encode_generation(row)

    def encode_generation(self, row: Row, response_prefix: str = "") -> Encoding:
        """:meth:`encode_prompt` with ``response_prefix`` appended right after the generation prompt."""
        image = self.load_image(row)
        prompt = self.prompt_text(row.question, image is not None) + response_prefix
        enc = self.processor_inputs([prompt], None if image is None else [image])
        out: Encoding = {"input_ids": enc["input_ids"][0], "attention_mask": enc["attention_mask"][0]}
        for key in self.TOKEN_TYPE_KEYS:
            if key in enc:
                out[key] = enc[key][0]
        for key in self.IMAGE_KEYS:
            if enc.get(key) is not None:
                out[key] = enc[key]
        return out

    def answer_ids(self, answer: str) -> list[int]:
        """The supervised ids of an answer: its tokens (no special tokens added) and the end token."""
        return [*self.tokenizer(str(answer), add_special_tokens=False).input_ids, self.end_id]

    def encode_train(self, row: Row) -> Encoding:
        """Prompt + every answer; labels on the answers' tokens and their end tokens only."""
        enc = self.encode_prompt(row)
        prompt_ids = enc["input_ids"]
        dtype = prompt_ids.dtype
        ids = [prompt_ids]
        labels = [torch.full_like(prompt_ids, IGNORE_INDEX)]
        for k, turn in enumerate(row.turns):
            if k > 0:
                tail_ids = self.tokenizer(self.turn_tail(turn.user), add_special_tokens=False).input_ids
                tail = torch.tensor(tail_ids, dtype=dtype)
                ids.append(tail)
                labels.append(torch.full_like(tail, IGNORE_INDEX))
            answer = torch.tensor(self.answer_ids(turn.assistant), dtype=dtype)
            ids.append(answer)
            labels.append(answer.clone())
        out: Encoding = dict(enc)
        out["input_ids"] = torch.cat(ids)
        out["labels"] = torch.cat(labels)
        out["attention_mask"] = torch.ones_like(out["input_ids"])
        extra = int(out["input_ids"].numel() - prompt_ids.numel())
        for key in self.TOKEN_TYPE_KEYS:
            if key in out:
                out[key] = torch.cat([out[key], torch.zeros(extra, dtype=out[key].dtype)])
        return out
