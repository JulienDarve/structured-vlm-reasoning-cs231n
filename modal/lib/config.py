"""Run configuration + Volume path layout.

All hyperparameters that vary across experiments live in `TrainConfig` and
`EvalConfig`. Path constants live in `Paths` and assume the Volume layout
documented in `upload_data.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


# ── Volume layout (mirrors what upload_data.py writes into /data) ────────────
class Paths:
    DATA_ROOT = "/data"
    ADAPTERS_ROOT = "/adapters"

    # Bbox coords in this pickle are in Qwen's resized frame for max_pixels=1003520
    # (1280*28*28). Regenerate via `modal run modal/rescale_pickle.py` if you
    # change TrainConfig.qwen_max_pixels.
    TRAIN_PICKLE = f"{DATA_ROOT}/exp6/augmented_train_5000_qwen_resized_1003520.pkl"
    TRAIN_PICKLE_ORIG_COORDS = f"{DATA_ROOT}/exp6/augmented_train_5000_qwen.pkl"
    LGT_JSONL = f"{DATA_ROOT}/LongPerceptualThought/LongGroundedThoughts_full.jsonl"
    LGT_BBOX_JSON = f"{DATA_ROOT}/LongPerceptualThought/lgt_bbox_complete.json"
    DOCCI_IMAGE_DIR = f"{DATA_ROOT}/LongPerceptualThought/docci/images"
    VSTAR_ROOT = f"{DATA_ROOT}/vstar_bench"

    # E1: qtype-routed region-relation SFT data (collaborator JSON + regen output)
    QTYPE_RR_DIR         = f"{DATA_ROOT}/qtype_region_relation"
    QTYPE_RR_TRAIN       = f"{QTYPE_RR_DIR}/lgt_qtype_region_relation_train.json"
    QTYPE_RR_DEV         = f"{QTYPE_RR_DIR}/lgt_qtype_region_relation_dev.json"
    QTYPE_RR_TEST        = f"{QTYPE_RR_DIR}/lgt_qtype_region_relation_test.json"
    QTYPE_RR_REGEN_TRAIN = f"{QTYPE_RR_DIR}/lgt_qtype_rr_regen_train.json"
    QTYPE_RR_REGEN_DEV   = f"{QTYPE_RR_DIR}/lgt_qtype_rr_regen_dev.json"
    QTYPE_RR_REGEN_TEST  = f"{QTYPE_RR_DIR}/lgt_qtype_rr_regen_test.json"

    @staticmethod
    def adapter(suffix: str) -> str:
        return f"{Paths.ADAPTERS_ROOT}/adapter_qwen_n5000_{suffix}"

    @staticmethod
    def loss_curve_json(suffix: str) -> str:
        return f"{Paths.ADAPTERS_ROOT}/loss_curve_{suffix}.json"

    @staticmethod
    def loss_curve_png(suffix: str) -> str:
        return f"{Paths.ADAPTERS_ROOT}/loss_curve_{suffix}.png"

    @staticmethod
    def _variant_suffix(suffix: str, prompt_variant: str) -> str:
        """Fold prompt_variant into the results-dir suffix so different prompt
        templates for the same adapter don't overwrite each other.

        The default "bbox" variant is omitted to preserve backward compatibility
        with existing result dirs on the volume; any other variant is appended
        as `<suffix>__<variant>`.
        """
        if prompt_variant == "bbox":
            return suffix
        return f"{suffix}__{prompt_variant}"

    @staticmethod
    def vstar_results_dir(suffix: str, prompt_variant: str = "bbox") -> str:
        s = Paths._variant_suffix(suffix, prompt_variant)
        return f"{Paths.ADAPTERS_ROOT}/inspect_lora_vstar_{s}"

    @staticmethod
    def lgt_results_dir(suffix: str, prompt_variant: str = "bbox") -> str:
        s = Paths._variant_suffix(suffix, prompt_variant)
        return f"{Paths.ADAPTERS_ROOT}/eval_lgt_{s}"

    @staticmethod
    def cv_bench_results_dir(suffix: str, prompt_variant: str = "bbox") -> str:
        s = Paths._variant_suffix(suffix, prompt_variant)
        return f"{Paths.ADAPTERS_ROOT}/eval_cv_bench_{s}"

    @staticmethod
    def mmvp_results_dir(suffix: str, prompt_variant: str = "bbox") -> str:
        s = Paths._variant_suffix(suffix, prompt_variant)
        return f"{Paths.ADAPTERS_ROOT}/eval_mmvp_{s}"

    @staticmethod
    def realworldqa_results_dir(suffix: str, prompt_variant: str = "bbox") -> str:
        s = Paths._variant_suffix(suffix, prompt_variant)
        return f"{Paths.ADAPTERS_ROOT}/eval_realworldqa_{s}"

    @staticmethod
    def mmstar_results_dir(suffix: str, prompt_variant: str = "bbox") -> str:
        s = Paths._variant_suffix(suffix, prompt_variant)
        return f"{Paths.ADAPTERS_ROOT}/eval_mmstar_v_{s}"


@dataclass
class TrainConfig:
    # Which assistant field in the training pickle to fit against.
    target_field: Literal["assistant_aug", "assistant_orig"] = "assistant_aug"
    # Disambiguates adapter / loss / eval output dirs across experiments.
    output_suffix: str = "r16"

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )

    # Optimizer
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    grad_accum: int = 16
    micro_batch: int = 1
    epochs: int = 1
    max_seq_len: int = 2048
    grad_clip: float = 1.0

    # Data
    train_pickle: str = Paths.TRAIN_PICKLE
    n_examples: int = 5000

    # Image preprocessing (Qwen2.5-VL min/max pixel caps)
    qwen_min_pixels: int = 256 * 28 * 28
    qwen_max_pixels: int = 1280 * 28 * 28

    seed: int = 42


@dataclass
class EvalConfig:
    adapter_suffix: str = "r16"            # which adapter on /adapters/ to load; "" = base Qwen, no adapter
    eval_vstar: bool = True
    eval_lgt: bool = True
    n_vstar: int = 191
    n_lgt: int = 200
    n_cv_bench: int = 500
    n_mmvp: int = 300
    n_realworldqa: int = 765
    n_mmstar: int = 1500
    max_new_tokens: int = 512
    do_sample: bool = False
    seed: int = 42
    qwen_min_pixels: int = 256 * 28 * 28
    qwen_max_pixels: int = 1280 * 28 * 28
    # Which prompt template to feed the model. "bbox" asks for Qwen grounding
    # tokens in the reasoning; "no_bbox" matches the colab baseline prompt.
    # Must be set explicitly per-run — not auto-derived from adapter_suffix.
    prompt_variant: Literal["bbox", "no_bbox"] = "bbox"
