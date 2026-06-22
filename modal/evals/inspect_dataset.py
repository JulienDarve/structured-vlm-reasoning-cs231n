"""Inspect a cached eval dataset on the cs231n-data volume.

Prints the dataset's columns, feature schema, and the first N raw rows so we
can diagnose loader bugs (wrong column names, unparseable option formats,
unexpected answer-letter schemes, etc.). For benchmarks whose loader filters
rows (e.g. dropping rows where options can't be parsed from the question
text), also reports how many rows would survive the loader's filter so the
true eval size is visible without running the model.

    modal run modal/evals/inspect_dataset.py --name mmstar_v
    modal run modal/evals/inspect_dataset.py --name mmstar_v --print-n 10
    modal run modal/evals/inspect_dataset.py --name cv_bench --print-n 3
"""
from __future__ import annotations

import os
import sys

_MODAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _MODAL_DIR not in sys.path:
    sys.path.insert(0, _MODAL_DIR)

from lib.app import VOLUMES, app, hf_secret, image  # noqa: E402
from lib.config import Paths  # noqa: E402


def _bump(d: dict[str, int], key: str) -> None:
    d[key] = d.get(key, 0) + 1


def _check_mmstar_v(ds) -> tuple[int, dict[str, int]]:
    from evals.mmstar import _extract_question_and_options

    survived = 0
    drops: dict[str, int] = {}
    for ex in ds:
        _q, opts = _extract_question_and_options(str(ex.get("question", "")))
        if not opts:
            _bump(drops, "no_options_parsed"); continue
        gt = str(ex.get("answer", "")).strip().upper()
        if gt not in opts:
            _bump(drops, "gt_not_in_parsed_options"); continue
        survived += 1
    return survived, drops


def _check_cv_bench(ds) -> tuple[int, dict[str, int]]:
    survived = 0
    drops: dict[str, int] = {}
    for ex in ds:
        choices = ex.get("choices") or []
        options = {chr(ord("A") + j): str(c) for j, c in enumerate(choices)}
        if not options:
            _bump(drops, "no_choices"); continue
        gt = str(ex.get("answer", "")).strip().upper().strip("()")
        if gt not in options and gt:
            for letter, text in options.items():
                if text.strip().lower() == gt.lower():
                    gt = letter; break
        if gt not in options:
            _bump(drops, "gt_not_in_options"); continue
        survived += 1
    return survived, drops


def _check_mmvp(cache_dir: str) -> tuple[int, dict[str, int], int]:
    """MMVP pairs an HF dataset (images) with a separate Questions.csv (metadata).
    Returns (survived, drops, n_pairs) where n_pairs = min(len(ds), len(csv))."""
    import csv as _csv
    from datasets import load_from_disk
    from evals.mmvp import _parse_options_field

    ds = load_from_disk(f"{cache_dir}/dataset")
    with open(f"{cache_dir}/Questions.csv", newline="", encoding="utf-8") as f:
        meta = list(_csv.DictReader(f))
    n_pairs = min(len(ds), len(meta))
    survived = 0
    drops: dict[str, int] = {}
    if len(meta) != len(ds):
        drops["images_vs_csv_mismatch"] = abs(len(meta) - len(ds))
    for i in range(n_pairs):
        m = meta[i]
        options = _parse_options_field(m.get("Options", ""))
        if not options:
            _bump(drops, "no_options_parsed"); continue
        gt = (m.get("Correct Answer") or "").strip().upper().strip("()")
        if gt not in options and gt:
            for letter, text in options.items():
                if text.strip().lower() == gt.lower():
                    gt = letter; break
        if gt not in options:
            _bump(drops, "gt_not_in_options"); continue
        survived += 1
    return survived, drops, n_pairs


def _check_realworldqa(ds) -> tuple[int, dict[str, int]]:
    from evals.realworldqa import _extract_question_and_options

    survived = 0
    drops: dict[str, int] = {}
    for i in range(len(ds)):
        ex = ds[i]
        _q, options = _extract_question_and_options(str(ex.get("question", "")))
        if not options:
            _bump(drops, "no_options_parsed (open-ended)"); continue
        gt = str(ex.get("answer", "")).strip().upper()
        if gt.startswith("(") and gt.endswith(")"):
            gt = gt[1:-1]
        if gt not in options and gt:
            for letter, text in options.items():
                if text.strip().lower() == gt.lower():
                    gt = letter; break
        if gt not in options:
            _bump(drops, "gt_not_in_options"); continue
        survived += 1
    return survived, drops


def _check_vstar(cache_dir: str) -> tuple[int, dict[str, int], int]:
    """V* lives as a JSONL snapshot, not a HuggingFace dataset.
    Returns (survived, drops, n_total)."""
    import json as _json
    from evals.vstar import parse_vstar_question

    jsonl = os.path.join(cache_dir, "test_questions.jsonl")
    rows: list[dict] = []
    with open(jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(_json.loads(line))
    survived = 0
    drops: dict[str, int] = {}
    for row in rows:
        _q, opts = parse_vstar_question(row["text"])
        if not opts:
            _bump(drops, "no_options_parsed"); continue
        gt = str(row.get("label", "")).strip().upper()
        if gt not in opts:
            _bump(drops, "gt_not_in_options"); continue
        survived += 1
    return survived, drops, len(rows)


@app.function(
    image=image,
    volumes=VOLUMES,
    secrets=[hf_secret],
    timeout=15 * 60,
)
def inspect(name: str, print_n: int = 3) -> dict:
    from datasets import load_from_disk

    cache_dir = f"{Paths.DATA_ROOT}/evals/{name}"
    if not os.path.isdir(cache_dir):
        raise FileNotFoundError(
            f"No cached dataset at {cache_dir}. Run the matching eval once to "
            "populate it (datasets are downloaded on first eval invocation)."
        )

    # ── Load + schema dump ──────────────────────────────────────────────────
    # Most benchmarks are a flat HF dataset on disk; MMVP nests an HF dataset
    # under <cache>/dataset, V* is a JSONL snapshot.
    is_hf_dataset = os.path.isfile(os.path.join(cache_dir, "dataset_info.json"))
    nested_mmvp = os.path.isdir(os.path.join(cache_dir, "dataset"))
    is_vstar = name == "vstar_bench"

    print(f"\n=== {name} @ {cache_dir} ===")

    if is_hf_dataset:
        ds = load_from_disk(cache_dir)
        print(f"  num_rows: {len(ds)}")
        print(f"  columns:  {ds.column_names}")
        print(f"  features:")
        for col, feat in ds.features.items():
            print(f"    {col}: {feat}")

        print(f"\n=== first {print_n} rows (truncated) ===")
        for i in range(min(print_n, len(ds))):
            ex = ds[int(i)]
            print(f"\n--- row {i} ---")
            for k, v in ex.items():
                s = repr(v)
                if len(s) > 600:
                    s = s[:600] + "...[truncated]"
                print(f"  {k}: {s}")
    elif nested_mmvp:
        ds = load_from_disk(f"{cache_dir}/dataset")
        print(f"  layout:   HF dataset under {cache_dir}/dataset + Questions.csv")
        print(f"  num_rows (images): {len(ds)}")
        print(f"  columns (images):  {ds.column_names}")
        import csv as _csv
        with open(f"{cache_dir}/Questions.csv", newline="", encoding="utf-8") as f:
            meta = list(_csv.DictReader(f))
        print(f"  num_rows (csv):    {len(meta)}")
        print(f"  csv columns:       {list(meta[0].keys()) if meta else '[]'}")
        print(f"\n=== first {print_n} csv rows (truncated) ===")
        for i in range(min(print_n, len(meta))):
            print(f"\n--- row {i} ---")
            for k, v in meta[i].items():
                s = repr(v)
                if len(s) > 600:
                    s = s[:600] + "...[truncated]"
                print(f"  {k}: {s}")
    elif is_vstar:
        import json as _json
        jsonl = os.path.join(cache_dir, "test_questions.jsonl")
        rows: list[dict] = []
        with open(jsonl) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(_json.loads(line))
        print(f"  layout:   JSONL snapshot at {jsonl}")
        print(f"  num_rows: {len(rows)}")
        print(f"  keys (row 0): {list(rows[0].keys()) if rows else '[]'}")
        print(f"\n=== first {print_n} rows (truncated) ===")
        for i in range(min(print_n, len(rows))):
            print(f"\n--- row {i} ---")
            for k, v in rows[i].items():
                s = repr(v)
                if len(s) > 600:
                    s = s[:600] + "...[truncated]"
                print(f"  {k}: {s}")
    else:
        raise RuntimeError(f"Unknown on-disk layout for {cache_dir}")

    # ── Loader filter sanity check (per-benchmark) ──────────────────────────
    survived: int | None = None
    n_considered: int | None = None
    drops: dict[str, int] = {}

    if name == "mmstar_v" and is_hf_dataset:
        survived, drops = _check_mmstar_v(ds)
        n_considered = len(ds)
    elif name == "cv_bench" and is_hf_dataset:
        survived, drops = _check_cv_bench(ds)
        n_considered = len(ds)
    elif name == "realworldqa" and is_hf_dataset:
        survived, drops = _check_realworldqa(ds)
        n_considered = len(ds)
    elif name == "mmvp" and nested_mmvp:
        survived, drops, n_considered = _check_mmvp(cache_dir)
    elif is_vstar:
        survived, drops, n_considered = _check_vstar(cache_dir)

    if survived is not None and n_considered is not None:
        print(f"\n=== loader filter sanity ===")
        print(f"  rows surviving loader filter: {survived} / {n_considered}  "
              f"({survived/n_considered:.1%})")
        for reason, count in drops.items():
            print(f"    dropped: {reason}: {count}")
    else:
        print(f"\n  (no loader sanity check registered for {name})")

    return {
        "name": name,
        "n_considered": n_considered,
        "survived_loader_filter": survived,
        "filter_breakdown": drops,
    }


ALL_NAMES = ("vstar_bench", "lgt", "cv_bench", "mmvp", "realworldqa", "mmstar_v")


@app.local_entrypoint()
def main(name: str = "mmstar_v", print_n: int = 3):
    """Inspect a cached eval dataset. `name` must match the dir under /data/evals/,
    OR be the literal "all" to scan every benchmark in sequence.
    Currently populated names: vstar_bench, mmstar_v, cv_bench, mmvp, realworldqa."""
    if name.strip().lower() == "all":
        # LGT lives outside /data/evals/ (it's a JSONL on the LongPerceptualThought
        # volume path), so skip it here — it has no loader filter to sanity-check.
        targets = [n for n in ALL_NAMES if n != "lgt"]
        summaries: dict[str, dict] = {}
        for n in targets:
            try:
                summaries[n] = inspect.remote(name=n, print_n=print_n)
            except FileNotFoundError as e:
                print(f"\n[{n}] SKIPPED: {e}")
                summaries[n] = {"error": str(e)}
        print("\n" + "=" * 60)
        print("LOADER FILTER SUMMARY")
        print("=" * 60)
        for n, s in summaries.items():
            if "error" in s:
                print(f"  {n:<14} (skipped — not cached)")
                continue
            survived = s.get("survived_loader_filter")
            considered = s.get("n_considered")
            if survived is None or considered is None:
                print(f"  {n:<14} (no sanity check registered)")
                continue
            pct = (survived / considered) if considered else 0.0
            flag = "" if pct >= 0.99 else "  ⚠ check loader"
            print(f"  {n:<14} {survived:>5} / {considered:<5}  ({pct:.1%}){flag}")
        return
    inspect.remote(name=name, print_n=print_n)
