"""Image retrieval for CoBe: DINOv2 embeddings of the public pools and of a task's training images, exact search."""

from cobe.transfer.cobe.retrieval.embed import ImageEncoder, PoolLayout, load_pool_layout, write_pool_part
from cobe.transfer.cobe.retrieval.search import brute_force_check, exact_search, nearest_other

__all__ = [
    "ImageEncoder",
    "PoolLayout",
    "brute_force_check",
    "exact_search",
    "load_pool_layout",
    "nearest_other",
    "write_pool_part",
]
