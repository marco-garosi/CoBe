"""Helpers shared by the model families: images, padding, decoding with log-probabilities, module lookup."""

from __future__ import annotations

import logging
from abc import abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

import torch
from jaxtyping import Float, Int
from PIL import Image
from torch import Tensor, nn
from transformers import StoppingCriteria, StoppingCriteriaList

from cobe.data.rows import Prediction, Row
from cobe.models.base import MLLM, Encoding, GenerationConfig, LayerHandle, MLLMConfig
from cobe.typing import IGNORE_INDEX

logger = logging.getLogger(__name__)

PaddingSide = Literal["left", "right"]

TOKEN_KEYS = ("input_ids", "attention_mask", "labels")

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def read_image(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def collate_encodings(
    items: Sequence[Encoding],
    pad_id: int,
    side: PaddingSide,
    token_type_keys: Iterable[str] = (),
    image_keys: Iterable[str] = (),
) -> Encoding:
    """Pad token-level tensors to the longest row and concatenate image tensors in row order."""
    if not items:
        msg = "cannot collate an empty batch"
        raise ValueError(msg)
    length = max(int(item["input_ids"].numel()) for item in items)
    fill = {"input_ids": pad_id, "labels": IGNORE_INDEX, "attention_mask": 0}
    keys = [k for k in TOKEN_KEYS if all(k in item for item in items)]
    keys += [k for k in token_type_keys if all(k in item for item in items)]
    batch: Encoding = {}
    for key in keys:
        value = fill.get(key, 0)
        out = torch.full((len(items), length), value, dtype=items[0][key].dtype)
        for i, item in enumerate(items):
            row = item[key]
            n = int(row.numel())
            if side == "right":
                out[i, :n] = row
            else:
                out[i, length - n :] = row
        batch[key] = out
    with_image = [item for item in items if "pixel_values" in item]
    for key in image_keys:
        if with_image and all(key in item for item in with_image):
            batch[key] = torch.cat([item[key] for item in with_image])
    return batch


@dataclass(frozen=True, slots=True)
class Decoded:
    """One generated answer: its kept token ids (end token excluded) and the decoding statistics."""

    token_ids: list[int]
    finished: bool
    mean_logprob: float | None
    num_tokens: int


def generation_kwargs(config: GenerationConfig) -> dict[str, Any]:
    """Keyword arguments of ``model.generate`` for a :class:`GenerationConfig`."""
    kwargs: dict[str, Any] = {
        "max_new_tokens": int(config.max_new_tokens),
        "repetition_penalty": 1.0,
        "num_beams": 1,
        "do_sample": bool(config.do_sample),
    }
    if config.do_sample:
        kwargs.update(temperature=float(config.temperature), top_p=float(config.top_p), top_k=int(config.top_k))
    return kwargs


def split_generated(
    sequences: Int[Tensor, "batch total"],
    prompt_length: int,
    eos_ids: set[int],
    logits: Sequence[Float[Tensor, "batch vocab"]] | None,
    pad_id: int | None = None,
) -> list[Decoded]:
    """Cut each generated row at its first end token and compute the mean log-probability."""
    chosen: list[list[float]] | None = None
    if logits is not None:
        steps = []
        for t, step in enumerate(logits):
            token = sequences[:, prompt_length + t].to(step.device).unsqueeze(1)
            steps.append(torch.log_softmax(step.float(), dim=-1).gather(1, token).squeeze(1))
        chosen = torch.stack(steps, dim=1).tolist() if steps else [[] for _ in range(sequences.shape[0])]
    out: list[Decoded] = []
    for i in range(sequences.shape[0]):
        new = sequences[i, prompt_length:].tolist()
        lps: list[float] = []
        kept: list[int] = []
        finished = False
        for t, token in enumerate(new):
            if pad_id is not None and token == pad_id and token not in eos_ids:
                break
            if chosen is not None:
                if t >= len(chosen[i]):
                    break
                lps.append(chosen[i][t])
            if token in eos_ids:
                finished = True
                break
            kept.append(token)
        mean = (sum(lps) / len(lps) if lps else float("-inf")) if chosen is not None else None
        out.append(Decoded(kept, finished, mean, len(kept) + int(finished)))
    return out


def eos_ids_of(model: nn.Module, extra: Iterable[int] = ()) -> set[int]:
    """The ids that stop generation: the model's ``generation_config.eos_token_id`` plus ``extra``."""
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    ids = set(eos if isinstance(eos, list) else ([] if eos is None else [eos]))
    ids.update(int(e) for e in extra)
    return {int(e) for e in ids}


class DecodedStop(StoppingCriteria):
    """Ends each row once one of ``stops`` appears in its decoded new tokens (special tokens skipped)."""

    def __init__(self, owner: TransformersMLLM, prompt_length: int, stops: Sequence[str]) -> None:
        self.owner = owner
        self.prompt_length = prompt_length
        self.stops = tuple(stops)

    def __call__(self, input_ids: Tensor, scores: Tensor, **kwargs: Any) -> Tensor:
        """Per-row ``True`` once the row's new text contains a stop string."""
        del scores, kwargs
        done = [
            any(stop in self.owner.decode(row[self.prompt_length :].tolist(), strip=False) for stop in self.stops)
            for row in input_ids
        ]
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


def ensure_stop_token(model: nn.Module, end_id: int) -> None:
    """Make generation stop at the end of an assistant turn."""
    gc = getattr(model, "generation_config", None)
    if gc is None:
        return
    current = gc.eos_token_id
    eos = current if isinstance(current, list) else ([] if current is None else [current])
    if int(end_id) not in [int(e) for e in eos]:
        gc.eos_token_id = [int(end_id)] + [int(e) for e in eos]
        logger.info("generation stops added: %s (the generation config lacked the end-of-turn id %d)", eos, end_id)


def find_attribute(root: nn.Module, paths: Sequence[str]) -> tuple[str, Any]:
    """Return the first dotted attribute path (and its value) that exists below ``root``."""
    for path in paths:
        value: Any = root
        for part in path.split("."):
            value = getattr(value, part, None)
            if value is None:
                break
        if value is not None:
            return path, value
    msg = f"none of {list(paths)} found on {type(root).__name__}"
    raise ValueError(msg)


def layer_module_names(
    root: nn.Module, layers_path: str, suffixes: Sequence[str], layers: Sequence[int] | None = None
) -> list[str]:
    """Qualified names (relative to ``root``) of the modules inside decoder layers whose name ends with a suffix."""
    prefix = layers_path + "."
    wanted = set(suffixes)
    names: list[str] = []
    for name, _ in root.named_modules():
        if not name.startswith(prefix) or name.rsplit(".", 1)[-1] not in wanted:
            continue
        index = int(name[len(prefix) :].split(".", 1)[0])
        if layers is None or index in layers:
            names.append(name)
    return names


class TransformersMLLM(MLLM):
    """Shared machinery of the transformers-based families: lazy loading, collate, generation, structure."""

    IMAGE_KEYS: ClassVar[tuple[str, ...]] = ("pixel_values",)
    TOKEN_TYPE_KEYS: ClassVar[tuple[str, ...]] = ()
    LAYER_PATHS: ClassVar[tuple[str, ...]] = ("model.language_model.layers", "language_model.layers", "model.layers")
    TRAIN_PADDING_SIDE: ClassVar[PaddingSide] = "right"

    def __init__(self, config: MLLMConfig, device: torch.device | str = "cpu") -> None:
        super().__init__(config, device)
        self._model: nn.Module | None = None

    @property
    def model(self) -> nn.Module:
        """The network (loaded on first access)."""
        if self._model is None:
            self.load()
        assert self._model is not None
        return self._model

    @model.setter
    def model(self, module: nn.Module) -> None:
        self._model = module

    @property
    def loaded(self) -> bool:
        """Whether the weights are loaded."""
        return self._model is not None

    def load(self) -> None:
        """Load the weights onto ``self.device`` in eval mode, generation stopping at the turn-end token."""
        if self._model is not None:
            return
        model = self.load_network()
        ensure_stop_token(model, self.end_id)
        self._model = model.to(self.device).eval()

    @abstractmethod
    def load_network(self) -> nn.Module:
        """Build the network with its weights (on the CPU or directly on ``self.device``)."""

    @property
    @abstractmethod
    def end_id(self) -> int:
        """Id of the token that ends an assistant turn (supervised; stops generation)."""

    @property
    @abstractmethod
    def pad_id(self) -> int:
        """Id written into padded ``input_ids`` positions."""

    @abstractmethod
    def decode(self, token_ids: Sequence[int], strip: bool = True) -> str:
        """Answer text of generated ids (end token excluded): special tokens skipped, whitespace stripped if asked."""

    def stop_kwargs(self, stops: Sequence[str], prompt_length: int) -> dict[str, Any]:
        """``generate`` arguments that end a row once one of ``stops`` appears in its decoded new text."""
        return {"stopping_criteria": StoppingCriteriaList([DecodedStop(self, prompt_length, stops)])}

    def collate(self, items: Sequence[Encoding], side: PaddingSide | None = None) -> Encoding:
        """Pad and stack encodings (the family's training padding side unless ``side`` is given)."""
        return collate_encodings(
            items,
            self.pad_id,
            side or self.TRAIN_PADDING_SIDE,
            token_type_keys=self.TOKEN_TYPE_KEYS,
            image_keys=self.IMAGE_KEYS,
        )

    def encode_generation(self, row: Row, response_prefix: str = "") -> Encoding:
        """The prompt of a generation call: :meth:`encode_prompt`, or with a response prefix the family's own."""
        if response_prefix:
            msg = f"{type(self).__name__} does not support a response prefix"
            raise NotImplementedError(msg)
        return self.encode_prompt(row)

    def generate(self, rows: Sequence[Row], config: GenerationConfig) -> list[Prediction]:
        """Answer the rows' first questions in one ``generate`` call (prompts left-padded)."""
        if not rows:
            return []
        prefix = config.response_prefix
        batch = self.collate([self.encode_generation(row, prefix) for row in rows], side="left")
        self.run_generate_hooks(rows, batch)
        model = self.model
        inputs = {k: v.to(self.device) for k, v in batch.items()}
        prompt_length = int(batch["input_ids"].shape[1])
        kwargs = generation_kwargs(config)
        if config.stop:
            kwargs.update(self.stop_kwargs(config.stop, prompt_length))
        if config.do_sample and config.seed is not None:
            torch.manual_seed(config.seed)
        with torch.inference_mode():
            out = cast(Any, model).generate(
                **inputs, **kwargs, output_logits=config.return_logprobs, return_dict_in_generate=True
            )
        pad = getattr(getattr(model, "generation_config", None), "pad_token_id", None)
        decoded = split_generated(
            out.sequences,
            prompt_length,
            eos_ids_of(model, [self.end_id]),
            out.logits if config.return_logprobs else None,
            pad_id=None if pad is None else int(pad),
        )
        strip = not (prefix or config.stop)
        return [
            Prediction(
                uid=row.uid,
                text=self.decode(d.token_ids, strip=strip),
                mean_logprob=d.mean_logprob,
                num_tokens=d.num_tokens,
                truncated=not d.finished and len(d.token_ids) >= config.max_new_tokens,
            )
            for row, d in zip(rows, decoded, strict=True)
        ]

    @cached_property
    def layers_path(self) -> str:
        """Dotted path (below ``self.model``) of the decoder-layer list."""
        path, _ = find_attribute(self.model, self.LAYER_PATHS)
        return path

    def decoder_layers(self) -> Sequence[LayerHandle]:
        """The language model's decoder blocks, in order."""
        _, layers = find_attribute(self.model, [self.layers_path])
        return [LayerHandle(i, layer) for i, layer in enumerate(layers)]

    def layer_modules(self, suffixes: Sequence[str], layers: Sequence[int] | None = None) -> list[str]:
        """Qualified names (below ``self.model``) of decoder-layer modules ending with one of ``suffixes``."""
        return layer_module_names(self.model, self.layers_path, suffixes, layers)

    @property
    def hidden_size(self) -> int:
        """Width of the language model's hidden states."""
        cfg: Any = cast(Any, self.model).config
        text = cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)
        return int(text.hidden_size)
