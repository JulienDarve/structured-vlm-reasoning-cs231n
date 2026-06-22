"""CV-Bench eval (nyu-visionx/CV-Bench).

Multiple-choice 2D + 3D visual reasoning. The HF dataset exposes one row
per question with an in-memory PIL `image`, a free-form `question`, a
`choices` list, and the correct option as a single-letter `answer`.
"""
from __future__ import annotations

import random

from lib.app import VOLUMES, app, hf_secret, image
from lib.config import EvalConfig, Paths

from ._common import ensure_cached, run_mcq_eval


HF_REPO = "nyu-visionx/CV-Bench"
SPLIT = "test"


def _download_cv_bench(target: str) -> None:
    from datasets import load_dataset

    ds = load_dataset(HF_REPO, split=SPLIT)
    ds.save_to_disk(target)


def _load_rows(cache_dir: str, n: int, seed: int) -> list[dict]:
    from datasets import load_from_disk

    ds = load_from_disk(cache_dir)
    idxs = list(range(len(ds)))
    random.Random(seed).shuffle(idxs)
    idxs = idxs[: min(n, len(idxs))]

    rows: list[dict] = []
    for i in idxs:
        ex = ds[int(i)]
        choices = ex.get("choices") or []
        options = {chr(ord("A") + j): str(c) for j, c in enumerate(choices)}
        gt = str(ex.get("answer", "")).strip().upper().strip("()")
        # Some CV-Bench rows store the answer as the option text rather than a
        # letter; in that case look the text up in the choices list.
        if gt not in options and gt:
            for letter, text in options.items():
                if text.strip().lower() == gt.lower():
                    gt = letter
                    break
        rows.append({
            "qid": str(ex.get("idx", i)),
            "category": ex.get("task") or ex.get("type"),
            "image": ex["image"],
            "question": ex["question"],
            "options": options,
            "gt": gt,
        })
    return rows


@app.function(
    image=image,
    gpu="L40S",
    timeout=6 * 60 * 60,
    volumes=VOLUMES,
    secrets=[hf_secret],
)
def eval_cv_bench(cfg: EvalConfig) -> dict:
    cache_dir = ensure_cached("cv_bench", _download_cv_bench)
    rows = _load_rows(cache_dir, n=cfg.n_cv_bench, seed=cfg.seed)
    label = cfg.adapter_suffix or "base"
    return run_mcq_eval(
        cfg,
        eval_name="cv_bench",
        results_dir=Paths.cv_bench_results_dir(label, cfg.prompt_variant),
        rows=rows,
    )
