"""MMStar-V eval (Lin-Chen/MMStar, val split).

1500 vision-essential multiple-choice questions across six broad categories.
Each row provides a `question` whose body embeds option markers like
"A. text\nB. text", a single-letter `answer`, and a PIL `image`.
"""
from __future__ import annotations

import random
import re

from lib.app import VOLUMES, app, hf_secret, image
from lib.config import EvalConfig, Paths

from ._common import ensure_cached, run_mcq_eval


HF_REPO = "Lin-Chen/MMStar"
SPLIT = "val"


# MMStar's `question` field embeds the choices inline after an "Options:"
# marker, all on one line, separated by commas:
#   "Question text\nOptions: A: opt1., B: opt2., C: opt3., D: opt4."
# We tolerate `A.`, `A)`, `A:` markers (with or without a leading paren), and
# also fall back to multiline / paren-style formats so a single helper works
# for any MMStar-derived dataset.
_OPT_LABEL = r"\(?([A-D])[.):]"
_OPT_INLINE_RE = re.compile(rf"(?m)^\s*{_OPT_LABEL}\s+(.+?)\s*$")
_OPT_PAREN_RE = re.compile(r"\(([A-D])\)\s*([^()]+?)(?=\s*\([A-D]\)|$)")
# Inline-on-one-line: captures "A: text" up to the next ", B:" / ", C:" / ", D:" or EOS.
_OPT_COMMA_RE = re.compile(
    rf",?\s*{_OPT_LABEL}\s+(.+?)(?=,\s*\(?[A-D][.):]\s+|$)",
    re.DOTALL,
)


def _split_question_and_options_block(text: str) -> tuple[str, str]:
    """Return (question_text, options_block). Splits on the first "Options:"
    marker if present, otherwise on the first option-letter match."""
    m = re.search(r"\n?\s*Options?\s*:\s*", text, re.IGNORECASE)
    if m:
        return text[: m.start()].strip(), text[m.end():]
    return text, text


def _extract_question_and_options(text: str) -> tuple[str, dict[str, str]]:
    q, opts_block = _split_question_and_options_block(text)

    # 1) try multiline "A. foo" / "A) foo" / "A: foo"
    matches = list(_OPT_INLINE_RE.finditer(opts_block))
    if len(matches) >= 2:
        opts = {m.group(1).upper(): m.group(2).strip().rstrip(".,;") for m in matches}
        return q, opts

    # 2) try paren style "(A) foo (B) bar"
    matches = list(_OPT_PAREN_RE.finditer(opts_block))
    if len(matches) >= 2:
        opts = {m.group(1).upper(): m.group(2).strip().rstrip(".,;") for m in matches}
        return q, opts

    # 3) try inline-on-one-line "A: foo., B: bar., ..."
    matches = list(_OPT_COMMA_RE.finditer(opts_block))
    if len(matches) >= 2:
        opts = {m.group(1).upper(): m.group(2).strip().rstrip(".,;") for m in matches}
        return q, opts

    return text.strip(), {}


def _download_mmstar(target: str) -> None:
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
        question, options = _extract_question_and_options(str(ex.get("question", "")))
        if not options:
            continue
        gt = str(ex.get("answer", "")).strip().upper()
        if gt not in options:
            continue
        rows.append({
            "qid": str(ex.get("index", i)),
            "category": ex.get("category") or ex.get("l2_category"),
            "image": ex.get("image"),
            "question": question,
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
def eval_mmstar_v(cfg: EvalConfig) -> dict:
    cache_dir = ensure_cached("mmstar_v", _download_mmstar)
    rows = _load_rows(cache_dir, n=cfg.n_mmstar, seed=cfg.seed)
    label = cfg.adapter_suffix or "base"
    return run_mcq_eval(
        cfg,
        eval_name="mmstar_v",
        results_dir=Paths.mmstar_results_dir(label, cfg.prompt_variant),
        rows=rows,
    )
