"""Helpers shared across per-benchmark eval modules.

`ensure_cached` is the single entry point for "download a dataset the first
time it's needed, then read it from the cs231n-data Modal volume on every
subsequent run." Each eval passes a `loader(target_dir)` callback that knows
how to populate `target_dir` (typically via `datasets.load_dataset(...).save_to_disk`).
A `.ready` marker file is written on success so partially-downloaded dirs are
retried instead of silently reused.
"""
from __future__ import annotations

import json
import os
import re as _re
from typing import Callable

from lib.app import adapters_volume, volume
from lib.config import EvalConfig, Paths


def ensure_cached(name: str, loader: Callable[[str], None]) -> str:
    """Return /data/evals/<name>; populate it via `loader` on first call."""
    target = f"{Paths.DATA_ROOT}/evals/{name}"
    marker = os.path.join(target, ".ready")
    if os.path.exists(marker):
        print(f"[cache] hit  {name} -> {target}")
        return target
    print(f"[cache] miss {name} -> downloading to {target}")
    os.makedirs(target, exist_ok=True)
    loader(target)
    with open(marker, "w") as f:
        f.write("ready\n")
    volume.commit()
    return target


def write_results_json(out_dir: str, filename: str, payload: dict) -> str:
    """Write `payload` to `out_dir/filename` and commit the adapters volume."""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, filename)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    adapters_volume.commit()
    return out_path


# ── Generic MCQ answer parsing (shared by the new benchmarks) ────────────────
# Prompt templates live in evals/prompts.py and are selected per-run via
# EvalConfig.prompt_variant.


_LETTER_PATTERNS_TMPL = [
    r"(?:final answer|the answer|answer)[:\s]+\**({cls})\**",
    r"(?:therefore|thus|so)[,\s]+(?:the answer is\s*)?({cls})\b",
    r"\b({cls})\s+is\s+(?:correct|the (?:right|correct) answer)",
    r"(?:^|\n)\s*({cls})[.\s]*$",
    r"\(({cls})\)",
]


def parse_mcq_letter(response: str, valid: set[str]) -> str:
    """Pick the most plausible letter in `valid` from a free-form CoT response.

    Same strategy as parse_cot_letter in evals.vstar, but parameterised on the
    option set so benchmarks with 5+ choices (RealWorldQA, some MMStar items)
    work without hard-coding A-D.
    """
    if not valid or not response:
        return "?"
    valid_up = {v.upper() for v in valid}
    cls = "[" + "".join(sorted(valid_up)) + "]"
    for tmpl in _LETTER_PATTERNS_TMPL:
        matches = _re.findall(tmpl.format(cls=cls), response, flags=_re.IGNORECASE | _re.MULTILINE)
        for cand in reversed(matches):
            if cand.upper() in valid_up:
                return cand.upper()
    for ch in reversed(response.upper()):
        if ch in valid_up:
            return ch
    return "?"


# ── Shared MCQ generation + scoring loop ─────────────────────────────────────

def run_mcq_eval(
    cfg: EvalConfig,
    eval_name: str,
    results_dir: str,
    rows: list[dict],
) -> dict:
    """Drive a multiple-choice eval end-to-end against the configured adapter.

    Each `row` must provide: `image` (PIL.Image or filesystem path), `question`,
    `options` (dict[letter -> text]), `gt` (letter). Optional: `qid`, `category`,
    plus any extra fields you want preserved in the saved JSON.
    """
    from PIL import Image
    from tqdm.auto import tqdm

    from lib.bbox import count_bbox_citations_in_text, detect_degenerate_loop
    from lib.models import load_adapter, qwen_generate

    from .prompts import get_mcq_prompt

    build_prompt = get_mcq_prompt(cfg.prompt_variant)

    adapter_dir = Paths.adapter(cfg.adapter_suffix) if cfg.adapter_suffix else None
    print(f"[{eval_name}] loading model: {adapter_dir or 'base Qwen (no adapter)'}  "
          f"prompt_variant={cfg.prompt_variant}")
    model, processor = load_adapter(
        adapter_dir,
        min_pixels=cfg.qwen_min_pixels,
        max_pixels=cfg.qwen_max_pixels,
    )

    out_rows: list[dict] = []
    for ex in tqdm(rows, desc=eval_name):
        img = ex["image"]
        if not isinstance(img, Image.Image):
            try:
                img = Image.open(img)
            except Exception as e:  # noqa: BLE001
                print(f"  skip {ex.get('qid')}: {e}")
                continue
        if img.mode != "RGB":
            img = img.convert("RGB")

        prompt = build_prompt(ex["question"], ex["options"])
        response = qwen_generate(
            model, processor, img, prompt,
            max_new_tokens=cfg.max_new_tokens, do_sample=cfg.do_sample,
        )
        pred = parse_mcq_letter(response, set(ex["options"].keys()))
        n_boxes = count_bbox_citations_in_text(response)
        out_rows.append({
            "qid": ex.get("qid"),
            "category": ex.get("category"),
            "question": ex["question"],
            "options": ex["options"],
            "gt": ex["gt"],
            "pred": pred,
            "correct": pred == ex["gt"],
            "response": response,
            "response_len": len(response),
            "n_bbox_citations": n_boxes,
            "has_bbox": n_boxes > 0,
            "degenerate_loop": detect_degenerate_loop(response),
        })

    n = len(out_rows)
    summary = {
        "n": n,
        "accuracy": sum(r["correct"] for r in out_rows) / n if n else 0.0,
        "n_with_bbox": sum(r["has_bbox"] for r in out_rows),
        "total_bbox_citations": sum(r["n_bbox_citations"] for r in out_rows),
        "n_degenerate_loops": sum(r["degenerate_loop"] for r in out_rows),
    }
    cats = sorted({r["category"] for r in out_rows if r.get("category")})
    if cats:
        by_cat = {}
        for c in cats:
            sub = [r for r in out_rows if r.get("category") == c]
            by_cat[c] = {
                "n": len(sub),
                "accuracy": sum(r["correct"] for r in sub) / len(sub),
                "with_bbox": sum(r["has_bbox"] for r in sub),
            }
        summary["by_cat"] = by_cat

    out_path = write_results_json(
        results_dir,
        f"{eval_name}_results_n{n}.json",
        {
            "config": {
                "eval_name": eval_name, "eval_size": n,
                "max_new_tokens": cfg.max_new_tokens, "do_sample": cfg.do_sample,
                "adapter_dir": adapter_dir, "seed": cfg.seed,
                "prompt_variant": cfg.prompt_variant,
            },
            "summary": summary,
            "rows": out_rows,
        },
    )
    print(f"[{eval_name}] saved -> {out_path}  acc={summary['accuracy']:.1%}  "
          f"bbox_rate={(summary['n_with_bbox']/n if n else 0):.1%}")
    return summary
