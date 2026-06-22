"""LGT dataset inspection: subsample, print examples, and report length stats.

Reads `LongGroundedThoughts_full.jsonl` from the cs231n-data Modal volume,
prints a few rows, and reports user/assistant length distributions in
characters and Qwen tokens (used to pick a sensible eval max_new_tokens).

    modal run modal/experiments/lgt_data_exps.py
    modal run modal/experiments/lgt_data_exps.py --sample-n 500 --print-n 5

Also supports inspecting the augmented (and rescaled) training pickle to
verify bbox citations land in the expected resized-frame range:

    modal run modal/experiments/lgt_data_exps.py --pickle-path /data/exp6/augmented_train_5000_qwen_resized_1003520.pkl
    modal run modal/experiments/lgt_data_exps.py --pickle-path /data/exp6/augmented_train_5000_qwen_resized_1003520.pkl --print-n 8

And supports printing model outputs from a cached LGT eval results JSON on
the cs231n-adapters volume (written by `modal/evals/lgt.py`):

    modal run modal/experiments/lgt_data_exps.py --eval-suffix r16_nobbox
    modal run modal/experiments/lgt_data_exps.py --eval-suffix r16 --print-n 5 --only correct
    modal run modal/experiments/lgt_data_exps.py --eval-suffix r16 --only bbox
"""
from __future__ import annotations

import json
import os
import random
import statistics
import sys
from collections import Counter

# experiments/ is one level deeper than modal/, so make `lib` importable.
_MODAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _MODAL_DIR not in sys.path:
    sys.path.insert(0, _MODAL_DIR)

from lib.app import VOLUMES, app, hf_secret, image  # noqa: E402
from lib.config import Paths  # noqa: E402
from lib.models import QWEN_MODEL_ID  # noqa: E402


def _load_rows(path: str, n: int | None, seed: int) -> list[dict]:
    rows: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"Loaded {len(rows)} total rows from {path}")
    if n is not None and n < len(rows):
        rows = random.Random(seed).sample(rows, n)
        print(f"Subsampled to {len(rows)} rows (seed={seed})")
    return rows


def _role_text(entry: dict, role: str) -> str:
    for m in entry.get("messages", []):
        if m.get("role") == role:
            return m.get("content", "")
    return ""


def _describe(name: str, values: list[int]) -> None:
    if not values:
        print(f"  {name}: (empty)")
        return
    base = (
        f"  {name}: n={len(values)}  "
        f"mean={statistics.mean(values):.1f}  "
        f"median={statistics.median(values):.1f}  "
        f"min={min(values)}  max={max(values)}"
    )
    if len(values) >= 100:
        qs = statistics.quantiles(values, n=100)
        base += f"  p90={qs[89]:.0f}  p99={qs[98]:.0f}"
    print(base)


@app.function(
    image=image,
    volumes=VOLUMES,
    secrets=[hf_secret],
    timeout=30 * 60,
)
def inspect_lgt(sample_n: int = 1000, print_n: int = 3, seed: int = 0) -> dict:
    rows = _load_rows(Paths.LGT_JSONL, sample_n, seed)

    print(f"\n=== {print_n} sample rows ===")
    for i, r in enumerate(rows[:print_n]):
        print(f"\n--- sample {i} ---")
        print(f"image: {r.get('images', ['?'])[0]}")
        u = _role_text(r, "user")
        a = _role_text(r, "assistant")
        print(f"user ({len(u)} chars):\n{u[:600]}{'...' if len(u) > 600 else ''}")
        print(f"\nassistant ({len(a)} chars):\n{a[:1200]}{'...' if len(a) > 1200 else ''}")

    asst = [_role_text(r, "assistant") for r in rows]
    usr = [_role_text(r, "user") for r in rows]
    asst_chars = [len(a) for a in asst if a]
    usr_chars = [len(u) for u in usr if u]

    print("\n=== Character length stats ===")
    _describe("assistant chars", asst_chars)
    _describe("user chars", usr_chars)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN_MODEL_ID)
    asst_tokens = [len(tok.encode(a)) for a in asst if a]
    usr_tokens = [len(tok.encode(u)) for u in usr if u]
    print("\n=== Qwen token length stats ===")
    _describe("assistant tokens", asst_tokens)
    _describe("user tokens", usr_tokens)

    has_answer = sum(1 for a in asst if "<answer>" in a.lower())
    has_think = sum(1 for a in asst if "<think>" in a.lower())
    print(f"\n=== Format markers (n={len(asst)}) ===")
    print(f"  rows with <answer>: {has_answer}")
    print(f"  rows with <think>:  {has_think}")

    n_images = Counter(len(r.get("images", [])) for r in rows)
    print(f"  images-per-row distribution: {dict(n_images)}")

    return {
        "n_sampled": len(rows),
        "assistant_tokens_mean": statistics.mean(asst_tokens) if asst_tokens else 0,
        "assistant_tokens_median": statistics.median(asst_tokens) if asst_tokens else 0,
        "assistant_tokens_max": max(asst_tokens) if asst_tokens else 0,
    }


@app.function(
    image=image,
    volumes=VOLUMES,
    timeout=30 * 60,
)
def inspect_pickle(pickle_path: str, print_n: int = 4, seed: int = 0) -> dict:
    """Print a handful of augmented training rows from a pickle so coordinates
    in <|box_start|>...<|box_end|> tokens can be eyeballed against the
    image's resized frame. Designed for verifying the output of
    `modal/rescale_pickle.py`."""
    import pickle
    import re

    print(f"Loading pickle: {pickle_path}")
    with open(pickle_path, "rb") as f:
        rows = pickle.load(f)
    print(f"  {len(rows)} rows")

    box_re = re.compile(r"<\|box_start\|>\((\d+),(\d+)\),\((\d+),(\d+)\)<\|box_end\|>")

    keys_first = sorted(rows[0].keys()) if rows else []
    print(f"  row keys: {keys_first}")

    sample = random.Random(seed).sample(rows, min(print_n, len(rows)))
    n_boxes_total = 0
    n_oob = 0  # boxes whose coords exceed the row's resized dims

    for i, row in enumerate(sample):
        img_file = row.get("image_file") or os.path.basename(row.get("image_path", "?"))
        ow = row.get("orig_width")
        oh = row.get("orig_height")
        rw = row.get("resized_width")
        rh = row.get("resized_height")
        n_cit = row.get("n_citations")

        print(f"\n--- sample {i}: {img_file} ---")
        print(
            f"  dims: orig={ow}x{oh}  resized={rw}x{rh}  "
            f"scale_x={(rw/ow) if (ow and rw) else float('nan'):.3f}  "
            f"n_citations(meta)={n_cit}"
        )

        aug = row.get("assistant_aug", "") or ""
        boxes = box_re.findall(aug)
        n_boxes_total += len(boxes)
        if rw and rh:
            row_oob = sum(
                1 for (x1, y1, x2, y2) in boxes
                if max(int(x1), int(x2)) >= rw or max(int(y1), int(y2)) >= rh
            )
            n_oob += row_oob
            print(f"  boxes found in assistant_aug: {len(boxes)}  out-of-bounds: {row_oob}")
        else:
            print(f"  boxes found in assistant_aug: {len(boxes)}  (no resized dims on row)")

        for j, (x1, y1, x2, y2) in enumerate(boxes[:5]):
            print(f"    box[{j}] = ({x1},{y1}),({x2},{y2})")

        print(f"  USER ({len(row.get('user_text', ''))} chars):")
        print(f"    {row.get('user_text', '')[:300]!r}")
        print(f"  ASSISTANT_AUG ({len(aug)} chars):")
        idx = aug.find("<|box_start|>")
        start = max(0, idx - 80) if idx != -1 else 0
        print(f"    {aug[start:start+400]!r}")

    print(
        f"\nAcross {len(sample)} sampled rows: "
        f"{n_boxes_total} boxes total, {n_oob} out-of-bounds vs resized dims."
    )
    if n_oob > 0:
        print(
            "  ⚠ out-of-bounds boxes detected — check rescaling logic or row metadata."
        )

    return {"sampled": len(sample), "boxes": n_boxes_total, "oob": n_oob}


@app.function(
    image=image,
    volumes=VOLUMES,
    timeout=15 * 60,
)
def inspect_lgt_eval(
    eval_suffix: str,
    print_n: int = 5,
    seed: int = 0,
    only: str = "",
    results_filename: str = "",
    prompt_variant: str = "bbox",
) -> dict:
    """Print model outputs from a cached LGT eval results JSON.

    Reads `lgt_eval_results_n*.json` written by `modal/evals/lgt.py` from
    `Paths.lgt_results_dir(eval_suffix)` on the cs231n-adapters volume and
    prints `print_n` example rows (image, question, ground-truth, prediction,
    correctness, full response).

    `only` filters the rows before sampling:
      ""           — no filter
      "correct"    — predictions matching the ground-truth
      "incorrect"  — predictions disagreeing with the ground-truth
      "unparseable" — rows where pred is None
      "bbox"       — rows whose response contains >=1 bbox citation
      "no_bbox"    — rows whose response contains no bbox citations
      "degenerate" — rows flagged as degenerate loops

    `results_filename` overrides auto-discovery if multiple JSONs sit in
    the directory.
    """
    results_dir = Paths.lgt_results_dir(eval_suffix, prompt_variant)
    if not os.path.isdir(results_dir):
        raise FileNotFoundError(
            f"No LGT eval results directory for suffix '{eval_suffix}': {results_dir}"
        )

    if results_filename:
        candidates = [results_filename]
    else:
        candidates = sorted(
            f for f in os.listdir(results_dir)
            if f.startswith("lgt_eval_results_n") and f.endswith(".json")
        )
    if not candidates:
        raise FileNotFoundError(f"No lgt_eval_results_n*.json in {results_dir}")
    results_path = os.path.join(results_dir, candidates[-1])
    print(f"Loading LGT eval results: {results_path}")

    with open(results_path) as f:
        payload = json.load(f)

    summary = payload.get("summary", {})
    rows = payload.get("rows", [])
    print(f"  {len(rows)} rows in file")
    if summary:
        acc = summary.get("accuracy")
        acc_str = f"{acc:.1%}" if isinstance(acc, (int, float)) else "NA"
        print(f"  summary: n={summary.get('n')}  acc={acc_str}")
        print(
            f"           bbox_rate={summary.get('bbox_rate', 0):.1%}  "
            f"avg_tokens={summary.get('avg_resp_tokens', 0):.1f}  "
            f"degenerate_loops={summary.get('degenerate_loops', 0)}"
        )

    def _keep(r: dict) -> bool:
        if only == "":
            return True
        if only == "correct":
            return r.get("correct") is True
        if only == "incorrect":
            return r.get("correct") is False
        if only == "unparseable":
            return r.get("pred") is None
        if only == "bbox":
            return bool(r.get("has_bbox"))
        if only == "no_bbox":
            return not r.get("has_bbox")
        if only == "degenerate":
            return bool(r.get("degenerate_loop"))
        raise ValueError(f"Unknown --only filter: {only!r}")

    filtered = [r for r in rows if _keep(r)]
    print(f"  {len(filtered)} rows after filter only={only!r}")
    if not filtered:
        return {"n_rows": len(rows), "n_filtered": 0}

    sample = random.Random(seed).sample(filtered, min(print_n, len(filtered)))
    for i, r in enumerate(sample):
        print(f"\n--- sample {i}: {r.get('image_file')} ---")
        q = r.get("question", "") or ""
        resp = r.get("response", "") or ""
        print(f"  gt={r.get('gt')}  pred={r.get('pred')}  correct={r.get('correct')}  "
              f"n_bbox={r.get('n_bbox_citations')}  degenerate={r.get('degenerate_loop')}  "
              f"resp_len={r.get('response_len')}")
        print(f"  QUESTION ({len(q)} chars):")
        print(f"    {q[:600]}{'...' if len(q) > 600 else ''}")
        print(f"  RESPONSE ({len(resp)} chars):")
        print(f"    {resp}")

    return {"n_rows": len(rows), "n_filtered": len(filtered), "n_printed": len(sample)}


@app.local_entrypoint()
def main(
    sample_n: int = 1000,
    print_n: int = 3,
    seed: int = 0,
    pickle_path: str = "",
    eval_suffix: str = "",
    only: str = "",
    results_filename: str = "",
    prompt_variant: str = "bbox",
):
    """Three modes:

    --eval-suffix <suffix>  : print model outputs from cached LGT eval JSON
                              (e.g. r16, r16_nobbox). Pair with
                              `--prompt-variant no_bbox` to read the no-bbox
                              prompt run.
    --pickle-path <path>    : inspect augmented training pickle rows.
    (default)               : inspect the LGT JSONL dataset itself.
    """
    if eval_suffix:
        inspect_lgt_eval.remote(
            eval_suffix=eval_suffix,
            print_n=print_n,
            seed=seed,
            only=only,
            results_filename=results_filename,
            prompt_variant=prompt_variant,
        )
    elif pickle_path:
        inspect_pickle.remote(pickle_path=pickle_path, print_n=print_n, seed=seed)
    else:
        inspect_lgt.remote(sample_n=sample_n, print_n=print_n, seed=seed)
