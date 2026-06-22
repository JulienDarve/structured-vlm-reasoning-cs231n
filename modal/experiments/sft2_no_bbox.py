"""Experiment shim: CS_231N_Qwen_SFT_2_baseline_no_bbox — matched ablation.

Identical hyperparameters to sft2_bbox.py; only `target_field` and
`output_suffix` change. Trains on `assistant_orig` (bbox-free LGT traces).

    modal run modal/experiments/sft2_no_bbox.py
    modal run modal/experiments/sft2_no_bbox.py --train-gpu H100 --eval-gpu L40S
"""
from __future__ import annotations

import os
import sys

_MODAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _MODAL_DIR not in sys.path:
    sys.path.insert(0, _MODAL_DIR)

from lib.app import app  # noqa: E402
from lib.config import EvalConfig, TrainConfig  # noqa: E402
from evals.lgt import eval_lgt  # noqa: E402
from evals.vstar import eval_vstar  # noqa: E402
from train import train_run  # noqa: E402


@app.local_entrypoint()
def main(train_gpu: str = "L40S", eval_gpu: str = "L40S"):
    """GPU overrides accept any Modal GPU string (L40S, A100-40GB, A100-80GB, H100, L4, T4)."""
    cfg = TrainConfig(target_field="assistant_orig", output_suffix="r16_nobbox")
    adapter = train_run.with_options(gpu=train_gpu).remote(cfg)
    print(f"Adapter saved at {adapter}; launching evals.")
    eval_cfg = EvalConfig(adapter_suffix=cfg.output_suffix, prompt_variant="no_bbox")
    eval_vstar.with_options(gpu=eval_gpu).remote(eval_cfg)
    eval_lgt.with_options(gpu=eval_gpu).remote(eval_cfg)
