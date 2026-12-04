"""SAME's task-similarity prior: CLIP task prototypes."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Literal

import torch
import torch.nn.functional as F
from jaxtyping import Float
from PIL import Image
from torch import Tensor

from cobe.cl.same.layers import SameLinear

FEATURE_DIM = 768
MIXTURE_LOGIT_SCALE = 28.0
PROTOTYPE_KEYS = ("image_anchors", "text_anchors", "image_boundary", "text_boundary")


def expand2square(image: Image.Image, background: tuple[int, ...]) -> Image.Image:
    """LLaVA's ``expand2square``: pad the shorter side, centred, with ``background``."""
    width, height = image.size
    if width == height:
        return image
    if width > height:
        result = Image.new(image.mode, (width, width), background)
        result.paste(image, (0, (width - height) // 2))
        return result
    result = Image.new(image.mode, (height, height), background)
    result.paste(image, ((height - width) // 2, 0))
    return result


class Prototypes:
    """Task prototypes and the CLIP towers that feed them."""

    def __init__(
        self, task_num: int, device: torch.device, feature_dim: int = FEATURE_DIM, seed: int | None = None
    ) -> None:
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        self.task_num, self.device, self.feature_dim = int(task_num), device, int(feature_dim)
        self.image_anchors = [(0.1 * torch.randn(1, feature_dim, generator=g)).to(device) for _ in range(task_num)]
        self.text_anchors = [(0.1 * torch.randn(1, feature_dim, generator=g)).to(device) for _ in range(task_num)]
        self.image_boundary = [torch.ones(1, device=device) for _ in range(task_num)]
        self.text_boundary = [torch.ones(1, device=device) for _ in range(task_num)]
        self.clip: dict[str, Any] | None = None

    def to(self, dtype: torch.dtype) -> Prototypes:
        """Cast anchors and counts (bf16 while training, as PRISM's lists under DeepSpeed; fp32 at inference)."""
        for key in PROTOTYPE_KEYS:
            setattr(self, key, [t.to(dtype) for t in getattr(self, key)])
        return self

    def load_clip(self, path: str, dtype: torch.dtype = torch.bfloat16) -> None:
        """Load the frozen CLIP vision (with projection) and text towers, processor and tokenizer from ``path``."""
        from transformers import (
            CLIPImageProcessor,
            CLIPTextModel,
            CLIPTokenizer,
            CLIPVisionModelWithProjection,
        )

        vision: Any = CLIPVisionModelWithProjection.from_pretrained(path, dtype=dtype)
        text: Any = CLIPTextModel.from_pretrained(path, dtype=dtype)
        vision = vision.to(self.device).eval()
        text = text.to(self.device).eval()
        vision.requires_grad_(False)
        text.requires_grad_(False)
        self.clip = {
            "vision": vision,
            "text": text,
            "processor": CLIPImageProcessor.from_pretrained(path),
            "tokenizer": CLIPTokenizer.from_pretrained(path),
        }

    def set_clip(self, vision: Any, text: Any, processor: Any, tokenizer: Any) -> None:
        """Use already-loaded CLIP towers (shared between methods, or tiny ones in tests)."""
        self.clip = {"vision": vision.eval(), "text": text.eval(), "processor": processor, "tokenizer": tokenizer}

    @torch.no_grad()
    def features(
        self,
        images: Sequence[Image.Image | None],
        questions: Sequence[str],
        missing: Literal["none", "zeros"] = "none",
    ) -> tuple[Float[Tensor, "batch feat"] | None, Float[Tensor, "batch feat"]]:
        """CLIP features of the rows (in CLIP's dtype, as PRISM's towers)."""
        if self.clip is None:
            msg = "SAME prototypes: CLIP is not loaded"
            raise RuntimeError(msg)
        c = self.clip
        image_feat = None
        if any(im is not None for im in images) or (missing == "zeros" and images):
            if not all(im is not None for im in images) and missing != "zeros":
                msg = "SAME prototypes: a batch mixes rows with and without images"
                raise ValueError(msg)
            mean = tuple(int(x * 255) for x in c["processor"].image_mean)
            if all(im is not None for im in images):
                squares = [expand2square(im.convert("RGB"), mean) for im in images if im is not None]
                pix = c["processor"](images=squares, return_tensors="pt")["pixel_values"]
            else:
                present = [i for i, im in enumerate(images) if im is not None]
                size = c["processor"].crop_size
                h, w = (size["height"], size["width"]) if isinstance(size, dict) else (size.height, size.width)
                pix = torch.zeros(len(images), 3, h, w)
                if present:
                    squares = [expand2square(images[i].convert("RGB"), mean) for i in present]
                    pix[present] = c["processor"](images=squares, return_tensors="pt")["pixel_values"]
            image_feat = c["vision"](pixel_values=pix.to(self.device, c["vision"].dtype)).image_embeds
        tok = c["tokenizer"](
            list(questions), padding="longest", max_length=77, truncation=True, return_tensors="pt"
        ).to(self.device)
        text_feat = c["text"](**tok).pooler_output
        return image_feat, text_feat

    @torch.no_grad()
    def update(self, image_feat: Tensor | None, text_feat: Tensor, task_id: int) -> None:
        """``_update_running_prototypes``: running means with the counts (initial count 1 on the random anchor)."""
        bs = int(text_feat.shape[0])
        if image_feat is not None:
            old, cnt = self.image_anchors[task_id], self.image_boundary[task_id].clone()
            new_cnt = cnt + bs
            self.image_anchors[task_id] = ((old * cnt + image_feat.to(old.dtype).sum(dim=0)) / new_cnt).to(old.dtype)
            self.image_boundary[task_id] = new_cnt.to(cnt.dtype)
        old, cnt = self.text_anchors[task_id], self.text_boundary[task_id].clone()
        new_cnt = cnt + bs
        self.text_anchors[task_id] = ((old * cnt + text_feat.to(old.dtype).sum(dim=0)) / new_cnt).to(old.dtype)
        self.text_boundary[task_id] = new_cnt.to(cnt.dtype)

    @torch.no_grad()
    def mixture(self, image_feat: Tensor | None, text_feat: Tensor) -> Float[Tensor, " tasks"]:
        """``_compute_cosine_similarities`` + ``_similarities_to_mixture``, in fp32 (the bf16 features promoted)."""
        text_feat = text_feat.float()
        text_sims = torch.stack(
            [
                F.cosine_similarity(text_feat.unsqueeze(1), ta.float().unsqueeze(0), dim=2).max()
                for ta in self.text_anchors
            ]
        ).float()
        if image_feat is not None:
            image_feat = image_feat.float()
            image_sims = torch.stack(
                [
                    F.cosine_similarity(image_feat.unsqueeze(1), ia.float().unsqueeze(0), dim=2).max()
                    for ia in self.image_anchors
                ]
            ).float()
            sims = 0.2 * image_sims + 0.8 * text_sims
        else:
            sims = text_sims
        return F.softmax(sims * MIXTURE_LOGIT_SCALE, dim=0)

    def state(self) -> dict[str, list[Tensor]]:
        """Anchors and counts on the CPU, in their current dtype."""
        return {key: [t.detach().cpu().clone() for t in getattr(self, key)] for key in PROTOTYPE_KEYS}

    def load(self, state: dict[str, list[Tensor]]) -> None:
        """Restore :meth:`state`'s output in fp32 (PRISM's inference lists)."""
        for key in PROTOTYPE_KEYS:
            setattr(self, key, [t.to(self.device).float() for t in state[key]])

    def restore_exact(self, state: dict[str, list[Tensor]]) -> None:
        """Restore :meth:`state`'s output keeping each tensor's dtype (a resume checkpoint)."""
        for key in PROTOTYPE_KEYS:
            setattr(self, key, [t.to(self.device).clone() for t in state[key]])


def write_mix(layers: Iterable[SameLinear], mix: Tensor) -> None:
    """``_write_expert_mix_to_modules``: the prior into every SAME layer (``module.router``, fp32)."""
    for m in layers:
        vec = mix.detach()
        if vec.numel() != m.expert_num:
            v = torch.zeros(m.expert_num, dtype=vec.dtype, device=vec.device)
            v[: min(m.expert_num, vec.numel())] = vec[: m.expert_num]
            vec = v / (v.sum() + 1e-8)
        m.router = vec.to(device=m.lora_router.device, dtype=torch.float32)
