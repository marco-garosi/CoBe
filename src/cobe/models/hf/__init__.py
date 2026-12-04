"""Generic chat-template MLLM on transformers' auto classes (``@mllm("hf")``)."""

from cobe.models.hf.model import HFMLLM, HFConfig

__all__ = ["HFMLLM", "HFConfig"]
