"""SAME (Stabilized Mixture-of-Experts, arXiv 2602.01990) as a CL method; see :mod:`cobe.cl.same.method`."""

from cobe.cl.same.config import SAMEConfig
from cobe.cl.same.method import SAME

__all__ = ["SAME", "SAMEConfig"]
