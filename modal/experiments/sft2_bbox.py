"""Experiment shim: CS_231N_Qwen_SFT_2 — tamed LoRA + bbox-augmented targets.

Train on `assistant_aug` and write the adapter to /adapters/adapter_qwen_n5000_<suffix>,
then auto-eval on V* Bench and held-out LGT. Default suffix `r16_resized` reflects
that this run uses the rescaled-coords training pickle; the original suffix `r16`
is preserved as a sibling so the bbox-coord-accuracy ablation stays available.

    modal run modal/experiments/sft2_bbox.py
    modal run modal/experiments/sft2_bbox.py --train-gpu H100 --eval-gpu L40S
    modal run modal/experiments/sft2_bbox.py --output-suffix r16_resized_h100
"""
from __future__ import annotations

import os
import sys

# experiments/ is one level deeper than modal/, so make sibling entrypoints
# (train.py, evals.py) and the `lib` package importable.
_MODAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _MODAL_DIR not in sys.path:
    sys.path.insert(0, _MODAL_DIR)

from lib.app import app  # noqa: E402  (re-export so `modal run` finds the app)
from lib.config import EvalConfig, TrainConfig  # noqa: E402
from evals.lgt import eval_lgt  # noqa: E402
from evals.vstar import eval_vstar  # noqa: E402
from train import train_run  # noqa: E402


@app.local_entrypoint()
def main(
    train_gpu: str = "L40S",
    eval_gpu: str = "L40S",
    output_suffix: str = "r16_resized",
):
    """GPU overrides accept any Modal GPU string (L40S, A100-40GB, A100-80GB, H100, L4, T4).

    `output_suffix` controls the adapter and eval-results directory names so
    re-runs (e.g. with a different training pickle) don't clobber prior runs.
    """
    cfg = TrainConfig(target_field="assistant_aug", output_suffix=output_suffix)
    adapter = train_run.with_options(gpu=train_gpu).remote(cfg)
    print(f"Adapter saved at {adapter}; launching evals.")
    eval_cfg = EvalConfig(adapter_suffix=cfg.output_suffix)
    eval_vstar.with_options(gpu=eval_gpu).remote(eval_cfg)
    eval_lgt.with_options(gpu=eval_gpu).remote(eval_cfg)
