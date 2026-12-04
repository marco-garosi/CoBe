from __future__ import annotations

from collections.abc import Sequence

import torch

from cobe.data.rows import Row


def modality_length(row: Row) -> int:
    """PRISM's ``modality_lengths`` entry of one row: words of the conversation, negative for a row without an image.
    """
    words = sum(len(t.user.split()) + len(t.assistant.split()) for t in row.turns)
    if row.image is not None:
        return words + 1
    return -words


def modality_lengths(rows: Sequence[Row]) -> list[int]:
    """:func:`modality_length` of every row."""
    return [modality_length(r) for r in rows]


def split_to_even_chunks(indices: list[int], lengths: Sequence[int], num_chunks: int) -> list[list[int]]:
    """PRISM ``split_to_even_chunks``, verbatim: equal row counts, greedy balance of the total length."""
    if len(indices) % num_chunks != 0:
        return [indices[i::num_chunks] for i in range(num_chunks)]
    num_indices_per_chunk = len(indices) // num_chunks
    chunks: list[list[int]] = [[] for _ in range(num_chunks)]
    chunks_lengths: list[float] = [0 for _ in range(num_chunks)]
    for index in indices:
        shortest_chunk = chunks_lengths.index(min(chunks_lengths))
        chunks[shortest_chunk].append(index)
        chunks_lengths[shortest_chunk] += lengths[index]
        if len(chunks[shortest_chunk]) == num_indices_per_chunk:
            chunks_lengths[shortest_chunk] = float("inf")
    return chunks


def get_length_grouped_indices(
    lengths: Sequence[int], batch_size: int, world_size: int, generator: torch.Generator | None = None
) -> list[int]:
    """PRISM ``get_length_grouped_indices`` (``merge=True``), verbatim."""
    indices = torch.randperm(len(lengths), generator=generator)
    megabatch_size = world_size * batch_size
    megabatches = [indices[i : i + megabatch_size].tolist() for i in range(0, len(lengths), megabatch_size)]
    megabatches = [sorted(megabatch, key=lambda i: lengths[i], reverse=True) for megabatch in megabatches]
    split = [split_to_even_chunks(megabatch, lengths, world_size) for megabatch in megabatches]
    return [i for megabatch in split for batch in megabatch for i in batch]


def get_modality_length_grouped_indices(
    lengths: Sequence[int], batch_size: int, world_size: int, generator: torch.Generator | None = None
) -> list[int]:
    """PRISM ``get_modality_length_grouped_indices``: image rows and text-only rows grouped by length separately."""
    if not all(length != 0 for length in lengths):
        msg = "Should not have zero length."
        raise ValueError(msg)
    if all(length > 0 for length in lengths) or all(length < 0 for length in lengths):
        return get_length_grouped_indices(lengths, batch_size, world_size, generator=generator)
    mm_indices, mm_lengths = zip(*[(i, length) for i, length in enumerate(lengths) if length > 0], strict=True)
    lang_indices, lang_lengths = zip(*[(i, -length) for i, length in enumerate(lengths) if length < 0], strict=True)
    mm_shuffle = [mm_indices[i] for i in get_length_grouped_indices(mm_lengths, batch_size, world_size, generator)]
    lang_shuffle = [
        lang_indices[i] for i in get_length_grouped_indices(lang_lengths, batch_size, world_size, generator)
    ]
    megabatch_size = world_size * batch_size
    mm_megabatches = [mm_shuffle[i : i + megabatch_size] for i in range(0, len(mm_shuffle), megabatch_size)]
    lang_megabatches = [lang_shuffle[i : i + megabatch_size] for i in range(0, len(lang_shuffle), megabatch_size)]
    last_mm = mm_megabatches[-1]
    last_lang = lang_megabatches[-1]
    additional_batch = last_mm + last_lang
    megabatches = mm_megabatches[:-1] + lang_megabatches[:-1]
    megabatch_indices = torch.randperm(len(megabatches), generator=generator)
    megabatches = [megabatches[i] for i in megabatch_indices]
    if len(additional_batch) > 0:
        megabatches.append(sorted(additional_batch))
    return [i for megabatch in megabatches for i in megabatch]


def shard_batches(batches: list[list[int]], batch_size: int, world_size: int, rank_id: int) -> list[list[int]]:
    """Accelerate's ``BatchSamplerShard._iter_with_no_split`` for HF Trainer's setting, step for step."""
    out: list[list[int]] = []
    initial: list[int] = []
    to_yield: list[int] | None = None
    idx, batch = 0, list[int]()
    for idx, batch in enumerate(batches):
        if idx < world_size:
            initial += batch
        if idx % world_size == rank_id:
            to_yield = batch
        if idx % world_size == world_size - 1 and len(batch) == batch_size:
            assert to_yield is not None
            out.append(to_yield)
            to_yield = None
    if initial:
        if to_yield and len(to_yield) == batch_size:
            out.append(to_yield)
        while len(initial) < world_size * batch_size:
            initial += initial
        if len(batch) == batch_size:
            batch = []
            idx += 1
        cycle = 0
        while idx % world_size != 0 or len(batch) > 0:
            end = cycle + batch_size - len(batch)
            batch = batch + initial[cycle:end]
            if idx % world_size == rank_id:
                out.append(batch)
            cycle = end
            batch = []
            idx += 1
    return out


def rank_batches(
    lengths: Sequence[int], batch_size: int, world_size: int, rank_id: int, generator: torch.Generator
) -> list[list[int]]:
    """This rank's batches of one epoch in PRISM's order."""
    return grouped_rank_batches(lengths, batch_size, world_size, rank_id, generator, group_size=world_size)


def grouped_rank_batches(
    lengths: Sequence[int],
    batch_size: int,
    world_size: int,
    rank_id: int,
    generator: torch.Generator,
    *,
    group_size: int,
) -> list[list[int]]:
    """:func:`rank_batches` with HF Trainer's megabatch under gradient accumulation."""
    if not (all(length > 0 for length in lengths) or all(length < 0 for length in lengths)):
        flat = get_modality_length_grouped_indices(lengths, batch_size, group_size, generator)
    else:
        flat = get_length_grouped_indices([abs(length) for length in lengths], batch_size, group_size, generator)
    batches = [flat[i : i + batch_size] for i in range(0, len(flat), batch_size)]
    return shard_batches(batches, batch_size, world_size, rank_id)
