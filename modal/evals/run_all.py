"""Meta runner: schedule any subset of the six benchmark evals against an adapter.

Usage:
    modal run modal/evals/run_all.py --adapter-suffix r16              # all six
    modal run modal/evals/run_all.py --adapter-suffix r16 --which cv_bench,mmvp
    modal run modal/evals/run_all.py --base --which vstar              # base Qwen, V* only
    modal run modal/evals/run_all.py --adapter-suffix r16_nobbox --prompt-variant no_bbox
"""
from __future__ import annotations

import os
import sys

# `modal run modal/evals/run_all.py` puts the script's dir on sys.path; reach
# up one level so `from lib.app import app` (the shared Modal app) resolves.
_MODAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _MODAL_DIR not in sys.path:
    sys.path.insert(0, _MODAL_DIR)

from lib.app import app  # noqa: E402  (re-export so `modal run` finds the app)
from lib.config import EvalConfig  # noqa: E402

from evals.cv_bench import eval_cv_bench  # noqa: E402
from evals.lgt import eval_lgt  # noqa: E402
from evals.mmstar import eval_mmstar_v  # noqa: E402
from evals.mmvp import eval_mmvp  # noqa: E402
from evals.realworldqa import eval_realworldqa  # noqa: E402
from evals.vstar import eval_vstar  # noqa: E402


REGISTRY = {
    "vstar": eval_vstar,
    "lgt": eval_lgt,
    "cv_bench": eval_cv_bench,
    "mmvp": eval_mmvp,
    "realworldqa": eval_realworldqa,
    "mmstar": eval_mmstar_v,
}


@app.local_entrypoint()
def run(
    adapter_suffix: str = "r16",
    which: str = "all",  # "all" or csv of names from REGISTRY
    base: bool = False,
    gpu: str = "L40S",
    n_vstar: int = 191,
    n_lgt: int = 200,
    n_cv_bench: int = 500,
    n_mmvp: int = 300,
    n_realworldqa: int = 765,
    n_mmstar: int = 1500,
    prompt_variant: str = "bbox",  # "bbox" or "no_bbox" — see evals/prompts.py
):
    """GPU overrides accept any Modal GPU string (L40S, A100-40GB, H100, L4, ...)."""
    if base:
        adapter_suffix = ""

    cfg = EvalConfig(
        adapter_suffix=adapter_suffix,
        n_vstar=n_vstar,
        n_lgt=n_lgt,
        n_cv_bench=n_cv_bench,
        n_mmvp=n_mmvp,
        n_realworldqa=n_realworldqa,
        n_mmstar=n_mmstar,
        prompt_variant=prompt_variant,  # type: ignore[arg-type]
    )

    if which.strip().lower() == "all":
        selected = list(REGISTRY.keys())
    else:
        selected = [s.strip() for s in which.split(",") if s.strip()]
        unknown = [s for s in selected if s not in REGISTRY]
        if unknown:
            raise ValueError(
                f"Unknown eval(s): {unknown}. Choose from {list(REGISTRY.keys())} or 'all'."
            )

    print(f"Scheduling {len(selected)} eval(s) on gpu={gpu}: {selected}")
    calls = [(name, REGISTRY[name].with_options(gpu=gpu).spawn(cfg)) for name in selected]
    for name, call in calls:
        try:
            call.get()
            print(f"[{name}] done")
        except Exception as e:
            print(f"[{name}] FAILED: {e}")
