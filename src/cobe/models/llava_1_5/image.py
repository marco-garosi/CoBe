"""LLaVA-1.5 image preprocessing: pad to a square with the CLIP mean colour, then CLIP-336 preprocessing."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from jaxtyping import Float
from PIL import Image
from torch import Tensor

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGE_SIZE = 336


def expand2square(image: Image.Image, background: tuple[int, ...]) -> Image.Image:
    """Pad an image to a square, centred, with ``background``."""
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


def clip_preprocess(
    image: Image.Image,
    size: int = IMAGE_SIZE,
    crop: int = IMAGE_SIZE,
    mean: Sequence[float] = CLIP_MEAN,
    std: Sequence[float] = CLIP_STD,
) -> Float[Tensor, "3 crop crop"]:
    """Transformers 4.31's ``CLIPImageProcessor.preprocess`` of one RGB image (PIL resize path)."""
    array = np.array(image.convert("RGB"))
    height, width = array.shape[:2]
    short, long = (width, height) if width <= height else (height, width)
    new_short, new_long = size, int(size * long / short)
    out_h, out_w = (new_long, new_short) if width <= height else (new_short, new_long)
    resized = np.array(Image.fromarray(array).resize((out_w, out_h), resample=Image.Resampling.BICUBIC))
    top, left = (out_h - crop) // 2, (out_w - crop) // 2
    if top < 0 or left < 0:
        msg = f"image of {out_w}x{out_h} after resizing is smaller than the {crop}x{crop} crop"
        raise ValueError(msg)
    cropped = resized[top : top + crop, left : left + crop]
    scaled = (cropped * (1 / 255)).astype(np.float32)
    normalised = (scaled - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(normalised.transpose(2, 0, 1)))


def llava_pixels(
    image: Image.Image,
    mean: Sequence[float] = CLIP_MEAN,
    std: Sequence[float] = CLIP_STD,
    size: int = IMAGE_SIZE,
) -> Float[Tensor, "3 size size"]:
    """LLaVA-1.5's image tensor: :func:`expand2square` with the mean colour, then :func:`clip_preprocess`."""
    background = tuple(int(m * 255) for m in mean)
    return clip_preprocess(expand2square(image.convert("RGB"), background), size=size, crop=size, mean=mean, std=std)
