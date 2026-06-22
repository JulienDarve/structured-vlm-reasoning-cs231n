"""Print side-by-side samples from an E1 regen output file.

Loads a regen JSON from the Modal volume and prints N randomly sampled entries
showing the original canned assistant content alongside the new Qwen-generated
reasoning so you can eyeball quality before handing off to the collaborator.

Usage:
    modal run modal/inspect_regen.py                           # 5 samples, train
    modal run modal/inspect_regen.py --split dev --n 10
    modal run modal/inspect_regen.py --split dev --prompt-option option3 --n 10
    modal run modal/inspect_regen.py --split train --filter kept
    modal run modal/inspect_regen.py --split train --filter dropped
    modal run modal/inspect_regen.py --split train --tier evidence --n 10
"""
from __future__ import annotations

from collections import Counter
import json
import os
import random
import re

import modal

from lib.app import VOLUMES, app, image, volume
from lib.bbox import count_bbox_citations_in_text, detect_degenerate_loop, has_bbox_in_text
from lib.config import Paths
from lib.data import load_qtype_json


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>\s*\(?([A-Da-d])\)?\s*</answer>", re.IGNORECASE)
PROMPT_OPTIONS = ("option1", "option3")


def _normalize_prompt_option(prompt_option: str) -> str:
    prompt_option = prompt_option.lower().strip()
    if prompt_option not in PROMPT_OPTIONS:
        raise ValueError(f"Unknown prompt_option '{prompt_option}'. Use one of {PROMPT_OPTIONS}.")
    return prompt_option


def _apply_prompt_option_to_output_path(path: str, prompt_option: str) -> str:
    if prompt_option == "option1":
        return path
    stem, ext = os.path.splitext(path)
    return f"{stem}_{prompt_option}{ext or '.json'}"


def _strict_export_path(path: str, filter_by: str, tier: str) -> str:
    stem, ext = os.path.splitext(path)
    suffix_parts = ["strict"]
    if tier != "all":
        suffix_parts.append(tier)
    if filter_by != "all":
        suffix_parts.append(filter_by)
    return f"{stem}_{'_'.join(suffix_parts)}{ext or '.json'}"


def _parse_output(text: str | None) -> tuple[str | None, str | None]:
    if not isinstance(text, str) or not text:
        return None, None
    think_m = _THINK_RE.search(text)
    answer_m = _ANSWER_RE.search(text)
    think_body = think_m.group(1).strip() if think_m else None
    answer_letter = answer_m.group(1).upper() if answer_m else None
    return think_body, answer_letter


def _regen_diagnostics(entry: dict) -> dict:
    meta = entry.get("metadata", {})
    regen = entry.get("assistant_regen")
    think_body, pred = _parse_output(regen)
    gold = str(meta.get("answer_letter", "")).upper().strip()
    is_evidence = meta.get("regen_tier") == "evidence"
    text_for_bbox = think_body if think_body is not None else (regen or "")
    bbox_count = count_bbox_citations_in_text(text_for_bbox)
    bbox_present = has_bbox_in_text(text_for_bbox)
    bbox_gate_ok = (not is_evidence) or bbox_present
    degenerate = detect_degenerate_loop(text_for_bbox)
    parse_ok = think_body is not None and pred is not None
    answer_correct = parse_ok and bool(gold) and pred == gold
    strict_gate_passed = parse_ok and answer_correct and not degenerate and bbox_gate_ok
    if not parse_ok:
        strict_drop_reason = "parse_failure"
    elif not answer_correct:
        strict_drop_reason = "answer_mismatch"
    elif degenerate:
        strict_drop_reason = "degenerate"
    elif not bbox_gate_ok:
        strict_drop_reason = "no_bbox"
    else:
        strict_drop_reason = None
    return {
        "parse_ok": parse_ok,
        "pred_answer": pred,
        "gold_answer": gold or "?",
        "answer_correct": answer_correct,
        "bbox_count": bbox_count,
        "bbox_present": bbox_present,
        "bbox_gate_ok": bbox_gate_ok,
        "degenerate": degenerate,
        "strict_gate_passed": strict_gate_passed,
        "strict_drop_reason": strict_drop_reason,
    }


def _annotate_strict_metadata(entry: dict, diag: dict) -> dict:
    meta = entry.setdefault("metadata", {})
    meta["strict_gate_passed"] = diag["strict_gate_passed"]
    meta["strict_drop_reason"] = diag["strict_drop_reason"]
    meta["strict_pred_answer"] = diag["pred_answer"]
    meta["strict_gold_answer"] = diag["gold_answer"]
    meta["strict_bbox_count"] = diag["bbox_count"]
    meta["strict_bbox_present"] = diag["bbox_present"]
    meta["strict_bbox_gate_ok"] = diag["bbox_gate_ok"]
    meta["strict_degenerate"] = diag["degenerate"]
    return entry


def _yn(value: bool) -> str:
    return "YES" if value else "NO"


def _format_summary(
    entries: list[dict],
    split: str,
    filter_by: str,
    tier: str,
    prompt_option: str,
) -> str:
    diags = [_regen_diagnostics(e) for e in entries]
    total = len(entries)
    kept = sum(1 for e in entries if e.get("metadata", {}).get("regen_kept") is True)
    parse_ok = sum(1 for d in diags if d["parse_ok"])
    answer_correct = sum(1 for d in diags if d["answer_correct"])
    bbox_present = sum(1 for d in diags if d["bbox_present"])
    bbox_gate_ok = sum(1 for d in diags if d["bbox_gate_ok"])
    strict_passed = sum(1 for d in diags if d["strict_gate_passed"])
    degenerate = sum(1 for d in diags if d["degenerate"])
    stored_drop_reasons = Counter(
        e.get("metadata", {}).get("regen_drop_reason")
        for e in entries
        if e.get("metadata", {}).get("regen_drop_reason")
    )
    strict_drop_reasons = Counter(
        d["strict_drop_reason"] for d in diags if d["strict_drop_reason"]
    )

    def pct(x: int) -> str:
        return f"{x / max(total, 1) * 100:.1f}%"

    return "\n".join([
        "=" * 70,
        f"Diagnostics for {split} split  filter={filter_by}  tier={tier}  prompt_option={prompt_option}",
        f"Matched entries:        {total}",
        f"Stored kept:            {kept}/{total} ({pct(kept)})",
        f"Parse OK:               {parse_ok}/{total} ({pct(parse_ok)})",
        f"Answer correct:         {answer_correct}/{total} ({pct(answer_correct)})",
        f"BBox present:           {bbox_present}/{total} ({pct(bbox_present)})",
        f"BBox gate OK:           {bbox_gate_ok}/{total} ({pct(bbox_gate_ok)})",
        f"Degenerate bbox loop:   {degenerate}/{total} ({pct(degenerate)})",
        f"Strict gate passed:     {strict_passed}/{total} ({pct(strict_passed)})",
        f"Stored drop reasons:    {dict(stored_drop_reasons)}",
        f"Strict drop reasons:    {dict(strict_drop_reasons)}",
    ])


@app.function(image=image, volumes=VOLUMES)
def inspect(
    split: str = "train",
    n: int = 5,
    filter_by: str = "all",    # "all" | "kept" | "dropped"
    tier: str = "all",         # "all" | "evidence" | "vision_only"
    seed: int = 42,
    prompt_option: str = "option1",
    export_strict: bool = False,
    export_path: str | None = None,
) -> list[str]:
    """Load regen JSON from volume and return formatted sample strings."""
    prompt_option = _normalize_prompt_option(prompt_option)
    path_map = {
        "train": Paths.QTYPE_RR_REGEN_TRAIN,
        "dev":   Paths.QTYPE_RR_REGEN_DEV,
        "test":  Paths.QTYPE_RR_REGEN_TEST,
    }
    path = path_map.get(split.lower())
    if path is None:
        raise ValueError(f"Unknown split '{split}'.")
    path = _apply_prompt_option_to_output_path(path, prompt_option)

    entries = load_qtype_json(path)

    # Filter to entries that have been processed (have regen_tier in metadata)
    entries = [e for e in entries if "regen_tier" in e.get("metadata", {})]

    if tier != "all":
        entries = [e for e in entries if e["metadata"].get("regen_tier") == tier]

    if filter_by == "kept":
        entries = [e for e in entries if e["metadata"].get("regen_kept") is True]
    elif filter_by == "dropped":
        entries = [e for e in entries if e["metadata"].get("regen_kept") is False]

    if not entries:
        return [f"No entries matched filter tier={tier!r} filter_by={filter_by!r}."]

    rng = random.Random(seed)
    sample = rng.sample(entries, min(n, len(entries)))

    results = [_format_summary(entries, split, filter_by, tier, prompt_option)]

    if export_strict:
        out_path = export_path or _strict_export_path(path, filter_by, tier)
        strict_entries = []
        for entry in entries:
            diag = _regen_diagnostics(entry)
            if diag["strict_gate_passed"]:
                strict_entries.append(_annotate_strict_metadata(entry, diag))
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(strict_entries, f, ensure_ascii=False)
        volume.commit()
        results.append(
            "\n".join([
                "=" * 70,
                f"Exported strict-pass entries: {len(strict_entries)}/{len(entries)}",
                f"Output path: {out_path}",
            ])
        )

    for k, entry in enumerate(sample, 1):
        meta = entry.get("metadata", {})
        diag = _regen_diagnostics(entry)
        image_id  = meta.get("image_id", "?")
        qtype     = meta.get("question_type", "?")
        benefit   = meta.get("bbox_benefit", "?")
        entry_tier   = meta.get("regen_tier", "?")
        kept      = meta.get("regen_kept", "?")
        drop_reason = meta.get("regen_drop_reason") or "—"
        gate_passed = meta.get("regen_gate_passed", "?")
        gate_drop_reason = meta.get("regen_gate_drop_reason") or "—"
        gold      = meta.get("answer_letter", "?")

        user_content  = entry["messages"][1]["content"].replace("<image>", "").strip()
        orig_assistant = entry["messages"][2]["content"]
        regen_assistant = entry.get("assistant_regen") or "(none — dropped)"

        kept_label = f"YES (drop: {drop_reason})" if not kept else "YES"
        if kept is False:
            kept_label = f"NO  (reason: {drop_reason})"

        block = "\n".join([
            "═" * 70,
            f"Example {k} / {len(sample)}",
            f"Image: {image_id}   QType: {qtype}   Benefit: {benefit}   "
            f"Tier: {entry_tier}   Kept: {kept_label}",
            f"Gold answer: {gold}",
            (
                "Diagnostics: "
                f"parse_ok={_yn(diag['parse_ok'])}   "
                f"pred={diag['pred_answer'] or '?'}   "
                f"answer_correct={_yn(diag['answer_correct'])}   "
                f"bbox_count={diag['bbox_count']}   "
                f"bbox_present={_yn(diag['bbox_present'])}   "
                f"bbox_gate_ok={_yn(diag['bbox_gate_ok'])}   "
                f"degenerate={_yn(diag['degenerate'])}   "
                f"strict_gate={_yn(diag['strict_gate_passed'])}"
            ),
            f"Stored gate: passed={gate_passed}   drop_reason={gate_drop_reason}",
            "",
            "Question:",
            f"  {user_content[:300]}{'...' if len(user_content) > 300 else ''}",
            "",
            "── ORIGINAL (canned) " + "─" * 49,
            orig_assistant,
            "",
            "── REGEN (Qwen-generated) " + "─" * 44,
            regen_assistant,
        ])
        results.append(block)

    return results


@app.local_entrypoint()
def main(
    split: str = "train",
    n: int = 5,
    filter: str = "all",
    tier: str = "all",
    seed: int = 42,
    prompt_option: str = "option1",
    export_strict: bool = False,
    export_path: str | None = None,
):
    """Print regen sample entries from the volume.

    --filter: all | kept | dropped
    --tier:   all | evidence | vision_only
    --prompt-option: option1 | option3
    --export-strict: write strict-pass entries to a JSON file next to the input
    --export-path: optional explicit output path on the Modal volume
    """
    blocks = inspect.remote(
        split=split,
        n=n,
        filter_by=filter,
        tier=tier,
        seed=seed,
        prompt_option=prompt_option,
        export_strict=export_strict,
        export_path=export_path,
    )
    for block in blocks:
        print(block)
    n_samples = max(len(blocks) - 1, 0)
    print(f"\n({n_samples} samples printed from {split} split)")
