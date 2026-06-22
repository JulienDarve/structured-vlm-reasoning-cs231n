"""MMVP eval (MMVP/MMVP).

300 paired multiple-choice questions targeting CLIP-blind visual features.
The HF dataset has one row per question with columns roughly
`Index`, `Question`, `Options`, `Correct Answer`, plus a PIL `image`.
"""
from __future__ import annotations

import random
import re

from lib.app import VOLUMES, app, hf_secret, image
from lib.config import EvalConfig, Paths

from ._common import ensure_cached, run_mcq_eval


HF_REPO = "MMVP/MMVP"
SPLIT = "train"  # only split published


_OPT_RE = re.compile(r"\(([A-Z])\)\s*([^()]+?)(?=\s*\([A-Z]\)|$)", re.IGNORECASE)


def _parse_options_field(raw: str) -> dict[str, str]:
    """Options come as a single string like '(a) cat (b) dog'. Normalise to A/B/..."""
    matches = _OPT_RE.findall(str(raw or ""))
    return {letter.upper(): text.strip() for letter, text in matches}


def _download_mmvp(target: str) -> None:
    """The HF `MMVP/MMVP` repo exposes images via `load_dataset` but keeps the
    Question/Options/Correct Answer metadata in a separate `Questions.csv` that
    the auto-loader silently drops. Pull both and save them side by side."""
    import shutil

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    ds = load_dataset(HF_REPO, split=SPLIT)
    ds.save_to_disk(f"{target}/dataset")
    csv_path = hf_hub_download(repo_id=HF_REPO, filename="Questions.csv", repo_type="dataset")
    shutil.copy(csv_path, f"{target}/Questions.csv")


def _load_rows(cache_dir: str, n: int, seed: int) -> list[dict]:
    import csv

    from datasets import load_from_disk

    ds = load_from_disk(f"{cache_dir}/dataset")
    with open(f"{cache_dir}/Questions.csv", newline="", encoding="utf-8") as f:
        meta = list(csv.DictReader(f))
    if len(meta) != len(ds):
        print(f"[mmvp] WARNING: {len(meta)} csv rows vs {len(ds)} images — pairing by position anyway")

    idxs = list(range(min(len(ds), len(meta))))
    random.Random(seed).shuffle(idxs)
    idxs = idxs[: min(n, len(idxs))]

    rows: list[dict] = []
    for i in idxs:
        m = meta[i]
        options = _parse_options_field(m.get("Options", ""))
        gt = (m.get("Correct Answer") or "").strip().upper().strip("()")
        if gt not in options and gt:
            for letter, text in options.items():
                if text.strip().lower() == gt.lower():
                    gt = letter
                    break
        rows.append({
            "qid": str(m.get("Index", i)),
            "image": ds[int(i)]["image"],
            "question": str(m.get("Question", "")),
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
def eval_mmvp(cfg: EvalConfig) -> dict:
    cache_dir = ensure_cached("mmvp", _download_mmvp)
    rows = _load_rows(cache_dir, n=cfg.n_mmvp, seed=cfg.seed)
    label = cfg.adapter_suffix or "base"
    return run_mcq_eval(
        cfg,
        eval_name="mmvp",
        results_dir=Paths.mmvp_results_dir(label, cfg.prompt_variant),
        rows=rows,
    )
