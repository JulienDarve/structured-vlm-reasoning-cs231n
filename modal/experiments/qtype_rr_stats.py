"""Print summary statistics for qtype_region_relation JSON splits.

Defaults to the local dev split used by z1_z2_qtype_rr.py:

    python modal/experiments/qtype_rr_stats.py
    python modal/experiments/qtype_rr_stats.py --split test
    python modal/experiments/qtype_rr_stats.py --path modal_data/qtype_region_relation/lgt_qtype_region_relation_dev.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "modal_data" / "qtype_region_relation"
SPLIT_PATHS = {
    "train": DEFAULT_DATA_DIR / "lgt_qtype_region_relation_train.json",
    "dev": DEFAULT_DATA_DIR / "lgt_qtype_region_relation_dev.json",
    "test": DEFAULT_DATA_DIR / "lgt_qtype_region_relation_test.json",
}

_REASONING_SPLIT_RE = re.compile(r"\bReasoning\s*:", re.IGNORECASE)
_SECTION_RE = re.compile(
    r"(?P<header>Relevant visual evidence|Derived spatial evidence|Derived visual relations)\s*:\s*",
    re.IGNORECASE,
)


def _pct(n: int, denom: int) -> str:
    return "0.0%" if denom == 0 else f"{n / denom:.1%}"


def _print_counter(title: str, counts: Counter[str], total: int) -> None:
    print(f"\n{title}")
    if not counts:
        print("  (none)")
        return
    width = max(len(str(k)) for k in counts)
    for key, count in counts.most_common():
        print(f"  {str(key).ljust(width)}  {count:5d}  {_pct(count, total)}")


def _evidence_status(entry: dict[str, Any]) -> str:
    messages = entry.get("messages", [])
    assistant = messages[2].get("content", "") if len(messages) > 2 else ""
    pre_reason = _REASONING_SPLIT_RE.split(assistant, maxsplit=1)[0]
    sections = {}
    matches = list(_SECTION_RE.finditer(pre_reason))
    for i, match in enumerate(matches):
        header = match.group("header").lower()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(pre_reason)
        sections[header] = pre_reason[start:end].strip()

    has_bbox = bool(sections.get("relevant visual evidence"))
    has_relations = bool(
        sections.get("derived spatial evidence")
        or sections.get("derived visual relations")
    )
    if has_bbox and has_relations:
        return "bbox_and_relations"
    if has_bbox:
        return "bbox_only"
    if has_relations:
        return "relations_only"
    return "missing"


def _summarize(entries: list[dict[str, Any]], path: Path) -> None:
    total = len(entries)
    print(f"Path: {path}")
    print(f"Total examples: {total}")

    qtype_counts: Counter[str] = Counter()
    benefit_counts: Counter[str] = Counter()
    used_bbox_counts: Counter[str] = Counter()
    answer_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    evidence_counts: Counter[str] = Counter()
    qtype_benefit_counts: dict[str, Counter[str]] = defaultdict(Counter)

    missing = Counter()
    unique_images = set()
    unique_questions = set()

    for entry in entries:
        meta = entry.get("metadata", {})
        qtype = str(meta.get("question_type") or "missing")
        benefit = str(meta.get("bbox_benefit") or "missing")
        used_bbox = str(bool(meta.get("qtype_used_bbox", False)))
        answer = str(meta.get("answer_letter") or meta.get("normalized_answer") or "missing")
        source = str(meta.get("source") or "missing")
        image_id = meta.get("image_id")
        qid = meta.get("mcq_unique_id")

        qtype_counts[qtype] += 1
        benefit_counts[benefit] += 1
        used_bbox_counts[used_bbox] += 1
        answer_counts[answer] += 1
        source_counts[source] += 1
        evidence_counts[_evidence_status(entry)] += 1
        qtype_benefit_counts[qtype][benefit] += 1

        if image_id:
            unique_images.add(str(image_id))
        else:
            missing["image_id"] += 1
        if qid:
            unique_questions.add(str(qid))
        else:
            missing["mcq_unique_id"] += 1
        for field in ("question_type", "bbox_benefit", "answer_letter"):
            if not meta.get(field):
                missing[field] += 1

    print(f"Unique images: {len(unique_images)}")
    print(f"Unique question IDs: {len(unique_questions)}")

    _print_counter("Question types", qtype_counts, total)
    _print_counter("Bbox benefit labels", benefit_counts, total)
    _print_counter("qtype_used_bbox", used_bbox_counts, total)
    _print_counter("Evidence availability", evidence_counts, total)
    _print_counter("Answer letters", answer_counts, total)
    _print_counter("Sources", source_counts, total)

    print("\nQuestion type x bbox benefit")
    qtype_width = max((len(q) for q in qtype_benefit_counts), default=5)
    benefit_names = sorted(benefit_counts)
    header = "  " + "question_type".ljust(qtype_width) + "  " + "  ".join(
        name.rjust(8) for name in benefit_names
    )
    print(header)
    for qtype, counts in sorted(qtype_benefit_counts.items()):
        cells = "  ".join(str(counts.get(name, 0)).rjust(8) for name in benefit_names)
        print(f"  {qtype.ljust(qtype_width)}  {cells}")

    if missing:
        _print_counter("Missing metadata fields", missing, total)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=sorted(SPLIT_PATHS),
        default="dev",
        help="Local qtype_region_relation split to inspect. Defaults to dev.",
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=None,
        help="Explicit JSON path. Overrides --split.",
    )
    args = parser.parse_args()

    path = args.path or SPLIT_PATHS[args.split]
    path = path.resolve()
    with path.open("r", encoding="utf-8") as f:
        entries = json.load(f)
    _summarize(entries, path)


if __name__ == "__main__":
    main()
