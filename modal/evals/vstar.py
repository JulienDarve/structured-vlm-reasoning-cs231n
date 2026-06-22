"""V* Bench eval.

Owns its own dataset I/O: questions + images are snapshot-downloaded from
``craigwu/vstar_bench`` into ``/data/evals/vstar_bench`` on first run, then
read from the cs231n-data Modal volume on every subsequent invocation.
"""
from __future__ import annotations

import json
import os
import random
import re

from lib.app import VOLUMES, app, hf_secret, image
from lib.config import EvalConfig, Paths

from ._common import ensure_cached, write_results_json
from .prompts import get_mcq_prompt


# ── Dataset I/O ──────────────────────────────────────────────────────────────

def _download_vstar(target: str) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="craigwu/vstar_bench",
        repo_type="dataset",
        local_dir=target,
        allow_patterns=[
            "test_questions.jsonl",
            "direct_attributes/*",
            "relative_position/*",
        ],
    )


_VSTAR_SUFFIX_RE = re.compile(
    r"\s*Answer with the option'?s? letter from the given choices directly\.?\s*$",
    re.IGNORECASE,
)
_VSTAR_OPTION_RE = re.compile(r"\(([A-Z])\)\s*")


def parse_vstar_question(text: str) -> tuple[str, dict[str, str]]:
    text = _VSTAR_SUFFIX_RE.sub("", text).strip()
    matches = list(_VSTAR_OPTION_RE.finditer(text))
    if not matches:
        return text, {}
    question = text[: matches[0].start()].strip()
    options: dict[str, str] = {}
    for i, m in enumerate(matches):
        letter = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        options[letter] = text[start:end].strip()
    return question, options


def load_vstar(vstar_root: str, n: int, seed: int) -> list[dict]:
    """Load (up to) `n` V* Bench questions from a local snapshot directory."""
    rows: list[dict] = []
    with open(os.path.join(vstar_root, "test_questions.jsonl")) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            q, opts = parse_vstar_question(row["text"])
            rows.append({
                "question_id": str(row["question_id"]),
                "category": row["category"],
                "image_path": os.path.join(vstar_root, row["image"]),
                "question": q,
                "options": opts,
                "answer": row["label"],
                "raw_text": row["text"],
            })
    random.Random(seed).shuffle(rows)
    return rows[: min(n, len(rows))]


_COT_PATTERNS = [
    re.compile(r"(?:final answer|the answer|answer)[:\s]+\**([A-D])\**", re.IGNORECASE),
    re.compile(r"(?:therefore|thus|so)[,\s]+(?:the answer is\s*)?([A-D])\b", re.IGNORECASE),
    re.compile(r"\b([A-D])\s+is\s+(?:correct|the (?:right|correct) answer)", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*([A-D])[.\s]*$", re.MULTILINE),
    re.compile(r"\(([A-D])\)"),
]


def parse_cot_letter(response: str, valid: set[str]) -> str:
    valid_up = {v.upper() for v in valid}
    for pat in _COT_PATTERNS:
        matches = pat.findall(response)
        if matches and matches[-1].upper() in valid_up:
            return matches[-1].upper()
    for ch in reversed(response.upper()):
        if ch in valid_up:
            return ch
    return "?"


# ── Modal eval function ──────────────────────────────────────────────────────

@app.function(
    image=image,
    gpu="L40S",
    timeout=6 * 60 * 60,
    volumes=VOLUMES,
    secrets=[hf_secret],
)
def eval_vstar(cfg: EvalConfig) -> dict:
    """Run V* Bench eval against the adapter at /adapters/adapter_qwen_n5000_<suffix>."""
    from collections import Counter

    from PIL import Image
    from tqdm.auto import tqdm

    from lib.bbox import count_bbox_citations_in_text, detect_degenerate_loop
    from lib.models import load_adapter, qwen_generate

    label = cfg.adapter_suffix or "base"
    adapter_dir = Paths.adapter(cfg.adapter_suffix) if cfg.adapter_suffix else None
    print(f"Loading model: {adapter_dir or 'base Qwen (no adapter)'}  "
          f"prompt_variant={cfg.prompt_variant}")
    model, processor = load_adapter(
        adapter_dir,
        min_pixels=cfg.qwen_min_pixels,
        max_pixels=cfg.qwen_max_pixels,
    )
    build_prompt = get_mcq_prompt(cfg.prompt_variant)

    vstar_root = ensure_cached("vstar_bench", _download_vstar)

    eval_set = load_vstar(vstar_root, n=cfg.n_vstar, seed=cfg.seed)
    print(f"V* eval set: {len(eval_set)}  "
          f"by_cat={dict(Counter(r['category'] for r in eval_set))}")

    rows = []
    for ex in tqdm(eval_set, desc="V*"):
        try:
            img = Image.open(ex["image_path"]).convert("RGB")
        except Exception as e:  # noqa: BLE001
            print(f"  skip {ex['question_id']}: {e}")
            continue
        prompt = build_prompt(ex["question"], ex["options"])
        response = qwen_generate(
            model, processor, img, prompt,
            max_new_tokens=cfg.max_new_tokens, do_sample=cfg.do_sample,
        )
        pred = parse_cot_letter(response, set(ex["options"].keys()))
        n_boxes = count_bbox_citations_in_text(response)
        rows.append({
            "qid": ex["question_id"],
            "category": ex["category"],
            "image_path": str(ex["image_path"]),
            "question": ex["question"],
            "options": ex["options"],
            "gt": ex["answer"],
            "pred": pred,
            "correct": pred == ex["answer"],
            "response": response,
            "response_len": len(response),
            "n_bbox_citations": n_boxes,
            "has_bbox": n_boxes > 0,
            "degenerate_loop": detect_degenerate_loop(response),
        })

    n = len(rows)
    summary = {
        "n": n,
        "accuracy": sum(r["correct"] for r in rows) / n if n else 0.0,
        "n_with_bbox": sum(r["has_bbox"] for r in rows),
        "total_bbox_citations": sum(r["n_bbox_citations"] for r in rows),
        "n_degenerate_loops": sum(r["degenerate_loop"] for r in rows),
    }
    by_cat = {}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {
            "n": len(sub),
            "accuracy": sum(r["correct"] for r in sub) / len(sub),
            "with_bbox": sum(r["has_bbox"] for r in sub),
            "total_bbox_citations": sum(r["n_bbox_citations"] for r in sub),
        }
    summary["by_cat"] = by_cat
    summary["prompt_variant"] = cfg.prompt_variant

    out_path = write_results_json(
        Paths.vstar_results_dir(label, cfg.prompt_variant),
        f"vstar_lora_outputs_n{n}.json",
        {**summary, "rows": rows},
    )
    print(f"V* results saved -> {out_path}")
    print(f"  accuracy={summary['accuracy']:.1%}  "
          f"bbox_rate={summary['n_with_bbox']/n:.1%}  "
          f"total_bboxes={summary['total_bbox_citations']}")
    return summary
