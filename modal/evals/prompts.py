"""Centralised eval prompt templates.

Each prompt is exposed as a builder taking the parsed question + options dict
and returning the final user-turn string. Eval modules select which builder to
call via `EvalConfig.prompt_variant` (see lib/config.py).

V* Bench and the generic MCQ benchmarks (CV-Bench / MMVP / RealWorldQA /
MMStar-V) share the same template — V* is itself multiple-choice once the
trailing "Answer with..." suffix is stripped (see evals/vstar.py).

Variants:
  "bbox"    — instructs the model to optionally cite visible objects with Qwen
              bbox grounding tokens in its reasoning. Use when evaluating an
              adapter that was trained on bbox-augmented assistant traces.
  "no_bbox" — drops the bbox-citation instruction entirely. Mirrors the
              baseline prompt used in the colab no-bbox SFT notebooks and is
              the right choice for adapters trained on assistant_orig (or any
              run that should not be asked to emit grounding tokens).
"""
from __future__ import annotations

PROMPT_VARIANTS = ("bbox", "no_bbox")


def _opts_str(options: dict[str, str]) -> str:
    return " ".join(f"({k}) {v}" for k, v in options.items())


def mcq_bbox(question: str, options: dict[str, str]) -> str:
    return (
        f"{question} {_opts_str(options)}\n"
        "Think step by step before answering. "
        "When useful, cite visible objects with Qwen bbox grounding tokens in your reasoning. "
        "Answer with the option's letter from the given choices directly."
    )


def mcq_no_bbox(question: str, options: dict[str, str]) -> str:
    return (
        f"{question} {_opts_str(options)}\n"
        "Think step by step before answering. "
        "Answer with the option's letter from the given choices directly."
    )


MCQ_PROMPTS = {
    "bbox": mcq_bbox,
    "no_bbox": mcq_no_bbox,
}


def get_mcq_prompt(variant: str):
    if variant not in MCQ_PROMPTS:
        raise ValueError(f"Unknown prompt_variant {variant!r}; expected one of {PROMPT_VARIANTS}")
    return MCQ_PROMPTS[variant]
