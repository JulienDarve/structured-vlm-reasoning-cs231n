"""Per-benchmark Modal eval functions plus the run_all dispatcher.

Each submodule owns its own dataset loader (caching to the cs231n-data
volume on first run), prompt builder, answer parser, and Modal function
that loads a model/adapter and writes a results JSON to cs231n-adapters.

Re-exports the existing V* / LGT entrypoints so legacy callers that do
``from evals import eval_vstar, eval_lgt`` keep working.
"""
from __future__ import annotations

from .cv_bench import eval_cv_bench
from .lgt import eval_lgt
from .mmstar import eval_mmstar_v
from .mmvp import eval_mmvp
from .realworldqa import eval_realworldqa
from .vstar import eval_vstar

__all__ = [
    "eval_cv_bench",
    "eval_lgt",
    "eval_mmstar_v",
    "eval_mmvp",
    "eval_realworldqa",
    "eval_vstar",
]
