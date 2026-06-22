"""RealWorldQA eval (visheratin/realworldqa).

The dataset is a mix of open-ended and multiple-choice questions. We
restrict to MCQ items (those whose `question` embeds option markers like
"(A)") so the shared MCQ scorer applies cleanly.
"""
from __future__ import annotations

import random
import re

from lib.app import VOLUMES, app, hf_secret, image
from lib.config import EvalConfig, Paths

from ._common import ensure_cached, run_mcq_eval


HF_REPO = "visheratin/realworldqa"
SPLIT = "test"


# Two common option markers in RealWorldQA prompts.
_OPT_PAREN_RE = re.compile(r"\(([A-Za-z])\)\s*([^()]+?)(?=\s*\([A-Za-z]\)|$)", re.IGNORECASE)
_OPT_LINE_RE = re.compile(r"(?m)^\s*([A-Za-z])[.)]\s+(.+?)\s*$")


def _extract_question_and_options(text: str) -> tuple[str, dict[str, str]]:
    """Strip option markers out of the question and return them as A/B/... dict."""
    matches = list(_OPT_PAREN_RE.finditer(text))
    if matches:
        opts = {m.group(1).upper(): m.group(2).strip() for m in matches}
        question = text[: matches[0].start()].strip()
        return question, opts
    matches = list(_OPT_LINE_RE.finditer(text))
    if matches:
        opts = {m.group(1).upper(): m.group(2).strip() for m in matches}
        question = text[: matches[0].start()].strip()
        return question, opts
    return text.strip(), {}


def _download_realworldqa(target: str) -> None:
    from datasets import load_dataset

    ds = load_dataset(HF_REPO, split=SPLIT)
    ds.save_to_disk(target)


def _load_rows(cache_dir: str, n: int, seed: int) -> list[dict]:
    from datasets import load_from_disk

    ds = load_from_disk(cache_dir)
    rows: list[dict] = []
    for i in range(len(ds)):
        ex = ds[i]
        raw_q = str(ex.get("question", ""))
        question, options = _extract_question_and_options(raw_q)
        if not options:
            continue  # skip open-ended items
        gt = str(ex.get("answer", "")).strip().upper()
        if gt.startswith("(") and gt.endswith(")"):
            gt = gt[1:-1]
        if gt not in options and gt:
            for letter, text in options.items():
                if text.strip().lower() == gt.lower():
                    gt = letter
                    break
        if gt not in options:
            continue  # cannot score
        rows.append({
            "qid": str(i),
            "image": ex.get("image"),
            "question": question,
            "options": options,
            "gt": gt,
        })
    random.Random(seed).shuffle(rows)
    return rows[: min(n, len(rows))]


@app.function(
    image=image,
    gpu="L40S",
    timeout=6 * 60 * 60,
    volumes=VOLUMES,
    secrets=[hf_secret],
)
def eval_realworldqa(cfg: EvalConfig) -> dict:
    cache_dir = ensure_cached("realworldqa", _download_realworldqa)
    rows = _load_rows(cache_dir, n=cfg.n_realworldqa, seed=cfg.seed)
    label = cfg.adapter_suffix or "base"
    return run_mcq_eval(
        cfg,
        eval_name="realworldqa",
        results_dir=Paths.realworldqa_results_dir(label, cfg.prompt_variant),
        rows=rows,
    )
