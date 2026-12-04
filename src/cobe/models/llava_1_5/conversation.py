"""LLaVA-1.5's ``vicuna_v1`` conversation template and its training-label masking (``preprocess_v1``)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from cobe.data.rows import Turn
from cobe.typing import IGNORE_INDEX

SYSTEM = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)
ROLES = ("USER", "ASSISTANT")
SEP = " "
SEP2 = "</s>"
IMAGE_TAG = "<image>"
IMAGE_MARKER = -200


def first_message(question: str, has_image: bool) -> str:
    if not has_image:
        return question
    return (IMAGE_TAG + "\n" + question.replace(IMAGE_TAG, "").strip()).strip()


def conversation_prompt(turns: Sequence[Turn], has_image: bool) -> str:
    """The full training conversation (every answer followed by ``</s>``)."""
    text = SYSTEM + SEP
    for k, turn in enumerate(turns):
        user = first_message(turn.user, has_image) if k == 0 else turn.user
        text += ROLES[0] + ": " + user + SEP
        text += ROLES[1] + ": " + turn.assistant + SEP2
    return text


def generation_prompt(question: str, has_image: bool) -> str:
    """The evaluation prompt: tag, newline, the question as given."""
    message = IMAGE_TAG + "\n" + question if has_image else question
    return SYSTEM + SEP + ROLES[0] + ": " + message + SEP + ROLES[1] + ":"


def image_token_ids(prompt: str, encode: Callable[[str], list[int]], bos_id: int) -> list[int]:
    chunks = [encode(chunk) for chunk in prompt.split(IMAGE_TAG)]
    ids: list[int] = []
    offset = 0
    if chunks and chunks[0] and chunks[0][0] == bos_id:
        offset = 1
        ids.append(chunks[0][0])
    for k, chunk in enumerate(chunks):
        if k > 0:
            ids.append(IMAGE_MARKER)
        ids.extend(chunk[offset:])
    return ids


@dataclass(frozen=True, slots=True)
class TrainIds:
    """Token ids (image as one marker) and labels of a training conversation."""

    input_ids: list[int]
    labels: list[int]
    masked_all: bool


def preprocess_v1(
    turns: Sequence[Turn],
    *,
    has_image: bool,
    encode: Callable[[str], list[int]],
    bos_id: int,
    pad_id: int,
    model_max_length: int,
) -> TrainIds:
    conversation = conversation_prompt(turns, has_image)
    if has_image:
        input_ids = image_token_ids(conversation, encode, bos_id)
        length_of: Callable[[str], int] = lambda text: len(image_token_ids(text, encode, bos_id))
    else:
        input_ids = encode(conversation)[:model_max_length]
        length_of = lambda text: len(encode(text))
    labels = list(input_ids)
    total_len = sum(1 for i in input_ids if i != pad_id)
    sep = SEP + ROLES[1] + ": "
    cur_len = 1
    labels[:cur_len] = [IGNORE_INDEX] * cur_len
    for rou in conversation.split(SEP2):
        if rou == "":
            break
        parts = rou.split(sep)
        if len(parts) != 2:
            break
        parts[0] += sep
        round_len = length_of(rou)
        instruction_len = length_of(parts[0]) - 2
        _mask(labels, cur_len, cur_len + instruction_len)
        cur_len += round_len
    _mask(labels, cur_len, len(labels))
    masked_all = cur_len < model_max_length and cur_len != total_len
    if masked_all:
        labels = [IGNORE_INDEX] * len(labels)
    return TrainIds(input_ids, labels, masked_all)


def _mask(labels: list[int], start: int, stop: int) -> None:
    """``labels[start:stop] = IGNORE_INDEX`` with tensor-slice semantics (clipped; empty when ``stop <= start``)."""
    for i in range(max(start, 0), min(stop, len(labels))):
        labels[i] = IGNORE_INDEX
