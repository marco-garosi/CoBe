"""Loading LLaVA-1.5 checkpoints into transformers' ``LlavaForConditionalGeneration``."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal, cast

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from torch import Tensor, nn
from transformers import (
    CLIPVisionConfig,
    GenerationConfig,
    LlamaConfig,
    LlavaConfig,
    LlavaForConditionalGeneration,
)

logger = logging.getLogger(__name__)

Layout = Literal["original", "hf"]

ORIGINAL_KEY_RULES: tuple[tuple[str, str], ...] = (
    (r"^model\.embed_tokens\.", "model.language_model.embed_tokens."),
    (r"^model\.layers\.", "model.language_model.layers."),
    (r"^model\.norm\.", "model.language_model.norm."),
    (r"^model\.mm_projector\.0\.", "model.multi_modal_projector.linear_1."),
    (r"^model\.mm_projector\.2\.", "model.multi_modal_projector.linear_2."),
    (r"^model\.vision_tower\.vision_tower\.vision_model\.", "model.vision_tower."),
    (r"^lm_head\.", "lm_head."),
)

CLIP_KEY_RULES: tuple[tuple[str, str], ...] = ((r"^vision_model\.", "model.vision_tower."),)

CLIP_L14_336 = {
    "hidden_size": 1024,
    "intermediate_size": 4096,
    "num_hidden_layers": 24,
    "num_attention_heads": 16,
    "image_size": 336,
    "patch_size": 14,
    "projection_dim": 768,
    "hidden_act": "quick_gelu",
    "layer_norm_eps": 1e-5,
}


def map_key(key: str, rules: tuple[tuple[str, str], ...] = ORIGINAL_KEY_RULES) -> str | None:
    """The transformers name of an original-layout key, or ``None`` if the key has no counterpart."""
    for pattern, replacement in rules:
        if re.match(pattern, key):
            return re.sub(pattern, replacement, key, count=1)
    return None


def detect_layout(config: dict[str, Any]) -> Layout:
    """``"hf"`` for a transformers Llava config (``text_config`` / ``vision_config``), else ``"original"``."""
    if "text_config" in config or "vision_config" in config:
        return "hf"
    if "mm_vision_tower" in config or "mm_projector_type" in config:
        return "original"
    msg = "not a LLaVA config: neither text_config/vision_config (llava-hf) nor mm_* fields (original release)"
    raise ValueError(msg)


def image_token_id(config: dict[str, Any]) -> int:
    """The placeholder id of image positions: ``image_token_index`` (hf) or the vocabulary size (original)."""
    if detect_layout(config) == "hf":
        return int(config.get("image_token_index", config.get("image_token_id", 32000)))
    return int(config["vocab_size"])


def original_llava_config(config: dict[str, Any], vision: dict[str, Any] | None = None) -> LlavaConfig:
    """A transformers ``LlavaConfig`` equivalent to an original-layout ``config.json``."""
    projector = config.get("mm_projector_type", "linear")
    if projector != "mlp2x_gelu":
        msg = f"only the mlp2x_gelu projector of LLaVA-1.5 is supported, got {projector!r}"
        raise ValueError(msg)
    if config.get("mm_use_im_start_end") or config.get("mm_use_im_patch_token"):
        msg = "image start/end or patch tokens are not used by LLaVA-1.5"
        raise ValueError(msg)
    rope = config.get("rope_scaling")
    if rope:
        msg = f"rope scaling is not supported for the original layout: {rope}"
        raise ValueError(msg)
    text = LlamaConfig(
        vocab_size=int(config["vocab_size"]),
        hidden_size=int(config["hidden_size"]),
        intermediate_size=int(config["intermediate_size"]),
        num_hidden_layers=int(config["num_hidden_layers"]),
        num_attention_heads=int(config["num_attention_heads"]),
        num_key_value_heads=int(config.get("num_key_value_heads", config["num_attention_heads"])),
        hidden_act=str(config.get("hidden_act", "silu")),
        max_position_embeddings=int(config.get("max_position_embeddings", 4096)),
        initializer_range=float(config.get("initializer_range", 0.02)),
        rms_norm_eps=float(config.get("rms_norm_eps", 1e-5)),
        pad_token_id=config.get("pad_token_id", 0),
        bos_token_id=config.get("bos_token_id", 1),
        eos_token_id=config.get("eos_token_id", 2),
        tie_word_embeddings=bool(config.get("tie_word_embeddings", False)),
        rope_parameters={"rope_type": "default", "rope_theta": float(config.get("rope_theta", 10000.0))},
    )
    vision_cfg = CLIPVisionConfig(**{**CLIP_L14_336, **(vision or {})})
    select = config.get("mm_vision_select_feature", "patch")
    return LlavaConfig(
        text_config=text,
        vision_config=vision_cfg,
        image_token_index=int(config["vocab_size"]),
        projector_hidden_act="gelu",
        vision_feature_layer=int(config.get("mm_vision_select_layer", -2)),
        vision_feature_select_strategy="default" if select == "patch" else "full",
        multimodal_projector_bias=True,
        tie_word_embeddings=bool(config.get("tie_word_embeddings", False)),
    )


def iter_weight_files(directory: Path) -> list[Path]:
    """The weight shards of a checkpoint directory (safetensors preferred, then PyTorch ``.bin``)."""
    for index_name, single in (
        ("model.safetensors.index.json", "model.safetensors"),
        ("pytorch_model.bin.index.json", "pytorch_model.bin"),
    ):
        index = directory / index_name
        if index.is_file():
            files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
            return [directory / f for f in files]
        if (directory / single).is_file():
            return [directory / single]
    msg = f"no weights (model.safetensors[.index.json] / pytorch_model.bin[.index.json]) in {directory}"
    raise FileNotFoundError(msg)


def iter_tensors(files: list[Path]) -> Iterator[tuple[str, Tensor]]:
    """Every (name, tensor) of the given weight files, on the CPU (memory-mapped where possible)."""
    for path in files:
        if path.suffix == ".safetensors":
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                for name in handle.keys():
                    yield name, handle.get_tensor(name)
        else:
            try:
                state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            except RuntimeError:
                state = torch.load(path, map_location="cpu", weights_only=True)
            yield from state.items()


def original_state_dict(
    files: list[Path],
    vision_files: list[Path] | None,
    dtype: torch.dtype,
    rules: tuple[tuple[str, str], ...] = ORIGINAL_KEY_RULES,
) -> dict[str, Tensor]:
    """The renamed state dict of an original-layout checkpoint (plus the CLIP tower's vision weights if given)."""
    state: dict[str, Tensor] = {}
    unknown: list[str] = []
    for name, tensor in iter_tensors(files):
        new = map_key(name, rules)
        if new is None:
            unknown.append(name)
            continue
        state[new] = tensor.to(dtype)
    if unknown:
        msg = f"{len(unknown)} original-layout keys have no transformers counterpart, e.g. {unknown[:5]}"
        raise ValueError(msg)
    has_tower = any(k.startswith("model.vision_tower.") for k in state)
    if not has_tower:
        if not vision_files:
            msg = "the checkpoint has no vision-tower weights and no CLIP checkpoint was given"
            raise ValueError(msg)
        for name, tensor in iter_tensors(vision_files):
            new = map_key(name, CLIP_KEY_RULES)
            if new is not None:
                state[new] = tensor.to(dtype)
    return {k: v for k, v in state.items() if not k.endswith("embeddings.position_ids")}


def _nest_tower(key: str) -> str:
    prefix = "model.vision_tower."
    return prefix + "vision_model." + key[len(prefix) :] if key.startswith(prefix) else key


def add_placeholder_row(model: nn.Module) -> None:
    """Give the input embedding one zero row for the image placeholder id (= the original vocabulary size)."""
    network: Any = model
    old = network.get_input_embeddings()
    assert isinstance(old, nn.Embedding)
    new = nn.Embedding(
        old.num_embeddings + 1, old.embedding_dim, padding_idx=old.padding_idx, dtype=old.weight.dtype
    ).to(old.weight.device)
    with torch.no_grad():
        new.weight[: old.num_embeddings] = old.weight
        new.weight[old.num_embeddings :] = 0
    network.set_input_embeddings(new)


def has_tower_weights(files: list[Path]) -> bool:
    """Whether original-layout weight files include the vision tower (read from the index or the key names)."""
    names: list[str] = []
    for candidate in (
        files[0].parent / "model.safetensors.index.json",
        files[0].parent / "pytorch_model.bin.index.json",
    ):
        if candidate.is_file():
            names = list(json.loads(candidate.read_text())["weight_map"])
            break
    else:
        for path in files:
            if path.suffix == ".safetensors":
                with safe_open(str(path), framework="pt", device="cpu") as handle:
                    names += list(handle.keys())
            else:
                names += list(torch.load(path, map_location="cpu", weights_only=True, mmap=True))
    return any(n.startswith("model.vision_tower.") for n in names)


_INV_FREQ_SUFFIX = ".rotary_emb.inv_freq"


def _drop_saved_rotary_frequencies(state: dict[str, Tensor], text_config: Any) -> None:
    """Remove the per-layer RoPE frequency buffers some original checkpoints carry, after checking them."""
    saved = [k for k in state if k.endswith(_INV_FREQ_SUFFIX)]
    if not saved:
        return
    head_dim = int(getattr(text_config, "head_dim", None) or text_config.hidden_size // text_config.num_attention_heads)
    rope = getattr(text_config, "rope_parameters", None) or {}
    theta = float(rope.get("rope_theta", getattr(text_config, "rope_theta", 10000.0)))
    expected = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))
    for key in saved:
        value = state.pop(key).float()
        if value.shape != expected.shape or not torch.allclose(value, expected, rtol=1e-2, atol=0.0):
            msg = f"{key}: saved RoPE frequencies differ from 1/theta^(2i/d) with theta={theta}, d={head_dim}"
            raise ValueError(msg)
    logger.info("dropped %d saved rotary inv_freq buffers (equal to the computed ones)", len(saved))


def load_original(
    directory: Path,
    vision_files: list[Path] | None,
    vision_config: dict[str, Any] | None,
    dtype: torch.dtype,
    attn_implementation: str,
    *,
    config: LlavaConfig | None = None,
    rules: tuple[tuple[str, str], ...] = ORIGINAL_KEY_RULES,
) -> nn.Module:
    """Build ``LlavaForConditionalGeneration`` from an original-layout checkpoint directory."""
    if config is None:
        config = original_llava_config(json.loads((directory / "config.json").read_text()), vision_config)
    with init_empty_weights(include_buffers=False):
        model: Any = cast(Any, LlavaForConditionalGeneration)._from_config(
            config, attn_implementation=attn_implementation, dtype=dtype
        )
    state = original_state_dict(iter_weight_files(directory), vision_files, dtype, rules)
    _drop_saved_rotary_frequencies(state, config.text_config)
    expected = set(model.state_dict())
    if not any(k in expected for k in state if k.startswith("model.vision_tower.")):
        state = {_nest_tower(k): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        msg = f"original-layout load: missing {missing[:5]} ({len(missing)}), unexpected {unexpected[:5]}"
        raise ValueError(msg)
    add_placeholder_row(model)
    if (directory / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(str(directory))
    else:
        text: Any = config.text_config
        model.generation_config = cast(Any, GenerationConfig)(
            bos_token_id=text.bos_token_id, eos_token_id=text.eos_token_id, pad_token_id=text.pad_token_id
        )
    logger.info("loaded original-layout LLaVA from %s (%d tensors)", directory.name, len(state))
    network: nn.Module = model
    return network


def load_hf(directory: str, dtype: torch.dtype, attn_implementation: str, local_files_only: bool) -> nn.Module:
    """``LlavaForConditionalGeneration.from_pretrained`` of a llava-hf checkpoint."""
    model: nn.Module = LlavaForConditionalGeneration.from_pretrained(
        directory, dtype=dtype, attn_implementation=attn_implementation, local_files_only=local_files_only
    )
    return model
