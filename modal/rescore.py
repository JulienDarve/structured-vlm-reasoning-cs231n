"""Re-score saved eval result JSONs without re-running the model.

Walks every benchmark's result directory for each adapter suffix, re-parses
predictions from saved `response` text, recomputes bbox-citation and
response-length stats, and writes `<original>_rescored.json` next to each
input.

Covered benchmarks: LGT, V*, CV-Bench, MMVP, RealWorldQA, MMStar-V.

Usage:
    modal run modal/rescore.py                                  # default suffixes
    modal run modal/rescore.py --suffixes base,r16,r16_nobbox
"""
from __future__ import annotations

import glob
import json
import os
from typing import Callable

from lib.app import VOLUMES, adapters_volume, app, image
from lib.config import Paths


def _load_rows(path: str) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    rows = data["rows"] if isinstance(data, dict) and "rows" in data else data
    return list(rows)


def _rescore_file(
    name: str,
    result_path: str,
    parse_pred: Callable[[dict], str | None],
) -> dict:
    """Rescore one results JSON. Writes <path>_rescored.json next to input."""
    from lib.bbox import count_bbox_citations_in_text

    rows = _load_rows(result_path)
    rescored: list[dict] = []
    missing_gt = 0
    for r in rows:
        gt = (r.get("gt") or "").strip().upper().strip("()")
        if not gt:
            missing_gt += 1
            continue
        pred = parse_pred(r)
        resp = r.get("response", "") or ""
        n_boxes = count_bbox_citations_in_text(resp)
        rescored.append({
            **r,
            "gt": gt,
            "pred": pred,
            "correct": (pred == gt) if pred else False,
            "response_len": len(resp),
            "n_bbox_citations": n_boxes,
            "has_bbox": n_boxes > 0,
        })

    n = len(rescored)
    n_pred = sum(1 for r in rescored if r["pred"])
    n_correct = sum(1 for r in rescored if r["correct"])
    n_with_bbox = sum(1 for r in rescored if r["has_bbox"])
    total_boxes = sum(r["n_bbox_citations"] for r in rescored)
    resp_lens = [r["response_len"] for r in rescored]

    summary: dict = {
        "n": n,
        "n_with_pred": n_pred,
        "n_correct": n_correct,
        "accuracy": (n_correct / n) if n else 0.0,
        "accuracy_over_scored": (n_correct / n_pred) if n_pred else 0.0,
        "missing_gt": missing_gt,
        "n_with_bbox": n_with_bbox,
        "bbox_rate": (n_with_bbox / n) if n else 0.0,
        "total_bbox_citations": total_boxes,
        "avg_bbox_citations": (total_boxes / n) if n else 0.0,
        "avg_response_len": (sum(resp_lens) / n) if n else 0.0,
        "max_response_len": max(resp_lens) if resp_lens else 0,
        "min_response_len": min(resp_lens) if resp_lens else 0,
    }

    cats = sorted({str(r["category"]) for r in rescored if r.get("category")})
    if cats:
        by_cat = {}
        for c in cats:
            sub = [r for r in rescored if r.get("category") == c]
            m = len(sub)
            by_cat[c] = {
                "n": m,
                "accuracy": (sum(r["correct"] for r in sub) / m) if m else 0.0,
                "n_with_bbox": sum(r["has_bbox"] for r in sub),
                "avg_bbox_citations": (sum(r["n_bbox_citations"] for r in sub) / m) if m else 0.0,
                "avg_response_len": (sum(r["response_len"] for r in sub) / m) if m else 0.0,
            }
        summary["by_cat"] = by_cat

    out_path = result_path.replace(".json", "_rescored.json")
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "rows": rescored}, f, indent=2)
    print(f"  {name:12s} {os.path.basename(result_path)} -> "
          f"acc={summary['accuracy']:.1%} ({n_correct}/{n}), "
          f"bbox_rate={summary['bbox_rate']:.1%}, "
          f"avg_boxes={summary['avg_bbox_citations']:.2f}, "
          f"avg_len={summary['avg_response_len']:.0f}"
          + (f", missing_gt={missing_gt}" if missing_gt else ""))
    return summary


def _benchmarks(suffix: str, prompt_variant: str) -> list[tuple[str, str, str, Callable]]:
    """Return (name, results_dir, glob_pattern, parse_pred) per benchmark.

    Ground truth is read directly from each row's `gt` field — every current
    eval writes it.
    """
    from evals._common import parse_mcq_letter
    from evals.lgt import parse_answer_letter
    from evals.vstar import parse_cot_letter

    def lgt_pred(r: dict) -> str | None:
        return parse_answer_letter(r.get("response", "") or "")

    def vstar_pred(r: dict) -> str | None:
        valid = set((r.get("options") or {}).keys()) or {"A", "B", "C", "D"}
        return parse_cot_letter(r.get("response", "") or "", valid)

    def mcq_pred(r: dict) -> str | None:
        valid = set((r.get("options") or {}).keys())
        return parse_mcq_letter(r.get("response", "") or "", valid)

    return [
        ("lgt",         Paths.lgt_results_dir(suffix, prompt_variant),         "lgt_eval_results_n*.json",    lgt_pred),
        ("vstar",       Paths.vstar_results_dir(suffix, prompt_variant),       "vstar_lora_outputs_n*.json",  vstar_pred),
        ("cv_bench",    Paths.cv_bench_results_dir(suffix, prompt_variant),    "cv_bench_results_n*.json",    mcq_pred),
        ("mmvp",        Paths.mmvp_results_dir(suffix, prompt_variant),        "mmvp_results_n*.json",        mcq_pred),
        ("realworldqa", Paths.realworldqa_results_dir(suffix, prompt_variant), "realworldqa_results_n*.json", mcq_pred),
        ("mmstar_v",    Paths.mmstar_results_dir(suffix, prompt_variant),      "mmstar_v_results_n*.json",    mcq_pred),
    ]


@app.function(image=image, volumes=VOLUMES, timeout=10 * 60)
def rescore(suffixes: list[str], prompt_variant: str = "bbox") -> dict:
    """Re-score every saved benchmark result JSON for the given adapter suffixes
    under the given prompt_variant directory layout."""
    results: dict[str, dict] = {}
    for suffix in suffixes:
        print(f"\n=== suffix={suffix}  prompt_variant={prompt_variant} ===")
        any_found = False
        for name, dir_, pattern, parser in _benchmarks(suffix, prompt_variant):
            if not os.path.isdir(dir_):
                continue
            for path in sorted(glob.glob(os.path.join(dir_, pattern))):
                if path.endswith("_rescored.json"):
                    continue
                any_found = True
                results[f"{name}:{suffix}:{os.path.basename(path)}"] = _rescore_file(
                    name, path, parser,
                )
        if not any_found:
            print("  (no result files found)")

    adapters_volume.commit()
    return results


@app.local_entrypoint()
def main(suffixes: str = "base,r16,r16_nobbox", prompt_variant: str = "bbox"):
    suffix_list = [s.strip() for s in suffixes.split(",") if s.strip()]
    rescore.remote(suffix_list, prompt_variant)
