"""Z1/Z2 zero-shot qtype region-relation experiment.

Runs base Qwen2.5-VL-7B-Instruct, with no adapter, on only the
qtype_region_relation dev split. This isolates the training-free prompt
conditions from the zero-shot justification note:

  D  - direct image + MCQ
  C  - direct image + MCQ + step-by-step reasoning
  B  - image + MCQ + precomputed bbox evidence
  BR - image + MCQ + bbox evidence + derived relation evidence

Usage:
    modal run modal/experiments/z1_z2_qtype_rr.py
    modal run modal/experiments/z1_z2_qtype_rr.py --max-examples 20 --batch-size 4
    modal run modal/experiments/z1_z2_qtype_rr.py --conditions D,C,B,BR --gpu H100
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict
from typing import Any

# experiments/ is one level deeper than modal/, so make sibling packages importable.
_MODAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _MODAL_DIR not in sys.path:
    sys.path.insert(0, _MODAL_DIR)

from lib.app import VOLUMES, app, hf_secret, image  # noqa: E402
from lib.config import Paths  # noqa: E402
from lib.data import load_qtype_json  # noqa: E402
from evals._common import parse_mcq_letter, write_results_json  # noqa: E402


CONDITION_ORDER = ("D", "C", "B", "BR")
RESULTS_DIR = f"{Paths.ADAPTERS_ROOT}/zeroshot_qtype_rr_dev"

DIRECT_ANSWER_INSTRUCTION = "Answer with the option letter from the given choices directly."
STEP_BY_STEP_INSTRUCTION = "Think step by step before answering."
EVIDENCE_INTRO = "Use the following precomputed visual evidence when it is helpful:"
BBOX_EVIDENCE_HEADER = "Relevant visual evidence:"
RELATION_EVIDENCE_HEADER = "Derived visual relations:"
NO_BBOX_EVIDENCE_TEXT = "No relevant visual evidence was selected."
NO_RELATION_EVIDENCE_TEXT = "No derived visual relations were selected."

_IMAGE_TAG_RE = re.compile(r"<image>\s*", re.IGNORECASE)
_REASONING_SPLIT_RE = re.compile(r"\bReasoning\s*:", re.IGNORECASE)
_QUESTION_TYPE_LINE_RE = re.compile(r"^\s*Question type\s*:.*$", re.IGNORECASE)
_SECTION_RE = re.compile(
    r"(?P<header>Relevant visual evidence|Derived spatial evidence|Derived visual relations)\s*:\s*",
    re.IGNORECASE,
)


def _strip_image_tag(text: str) -> str:
    return _IMAGE_TAG_RE.sub("", text or "").strip()


def _normalize_conditions(conditions: str) -> list[str]:
    wanted = [c.strip().upper() for c in conditions.split(",") if c.strip()]
    bad = [c for c in wanted if c not in CONDITION_ORDER]
    if bad:
        raise ValueError(
            f"Unknown condition(s): {bad}. Expected comma-separated subset of {CONDITION_ORDER}."
        )
    return [c for c in CONDITION_ORDER if c in set(wanted)]


def _split_evidence_sections(assistant_content: str) -> dict[str, str]:
    """Extract precomputed evidence from the assistant trace without gold reasoning.

    The collaborator trace stores the evidence before the "Reasoning:" label.
    This parser removes the qtype line because qtype is used for slicing, not as
    model input for this zero-shot prompt.
    """
    pre_reason = _REASONING_SPLIT_RE.split(assistant_content or "", maxsplit=1)[0]
    pre_reason = pre_reason.replace("<think>", "").replace("</think>", "").strip()
    lines = [
        line.rstrip()
        for line in pre_reason.splitlines()
        if not _QUESTION_TYPE_LINE_RE.match(line)
    ]
    pre_reason = "\n".join(lines).strip()
    if not pre_reason:
        return {"bbox": "", "relations": "", "status": "missing"}

    matches = list(_SECTION_RE.finditer(pre_reason))
    sections: dict[str, str] = {}
    for i, match in enumerate(matches):
        header = match.group("header").lower()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(pre_reason)
        body = pre_reason[start:end].strip()
        sections[header] = body

    bbox = sections.get("relevant visual evidence", "").strip()
    relation_parts = [
        sections.get("derived spatial evidence", "").strip(),
        sections.get("derived visual relations", "").strip(),
    ]
    relations = "\n".join(part for part in relation_parts if part).strip()

    if bbox and relations:
        status = "bbox_and_relations"
    elif bbox:
        status = "bbox_only"
    elif relations:
        status = "relations_only"
    else:
        status = "missing"
    return {"bbox": bbox, "relations": relations, "status": status}


def _build_prompt(condition: str, question: str, evidence: dict[str, str]) -> str:
    if condition == "D":
        return (
            f"{question}\n\n"
            f"{DIRECT_ANSWER_INSTRUCTION}"
        )
    if condition == "C":
        return (
            f"{question}\n\n"
            f"{STEP_BY_STEP_INSTRUCTION} "
            f"{DIRECT_ANSWER_INSTRUCTION}"
        )

    bbox = evidence.get("bbox", "").strip()
    relations = evidence.get("relations", "").strip()
    if not bbox:
        bbox = NO_BBOX_EVIDENCE_TEXT

    evidence_block = f"{BBOX_EVIDENCE_HEADER}\n{bbox}"
    if condition == "BR":
        if not relations:
            relations = NO_RELATION_EVIDENCE_TEXT
        evidence_block += f"\n\n{RELATION_EVIDENCE_HEADER}\n{relations}"

    return (
        f"{question}\n\n"
        f"{EVIDENCE_INTRO}\n"
        "---\n"
        f"{evidence_block}\n"
        "---\n\n"
        f"{DIRECT_ANSWER_INSTRUCTION}"
    )


def _prepare_examples(entries: list[dict], max_examples: int) -> list[dict[str, Any]]:
    if max_examples > 0:
        entries = entries[:max_examples]

    examples: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        meta = entry.get("metadata", {})
        messages = entry.get("messages", [])
        user_content = messages[1].get("content", "") if len(messages) > 1 else ""
        assistant_content = messages[2].get("content", "") if len(messages) > 2 else ""
        image_id = str(meta.get("image_id", "")).strip()
        evidence = _split_evidence_sections(assistant_content)

        examples.append({
            "idx": idx,
            "qid": meta.get("mcq_unique_id") or idx,
            "image_id": image_id,
            "image_path": os.path.join(Paths.DOCCI_IMAGE_DIR, f"{image_id}.jpg"),
            "question": _strip_image_tag(user_content),
            "gt": str(meta.get("answer_letter", "")).strip().upper(),
            "question_type": meta.get("question_type", "unknown"),
            "bbox_benefit": meta.get("bbox_benefit", "unknown"),
            "qtype_used_bbox": bool(meta.get("qtype_used_bbox", False)),
            "qtype_confidence": meta.get("qtype_confidence"),
            "evidence": evidence,
            "conditions": {},
        })
    return examples


def _accuracy(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    scored = []
    for row in rows:
        result = row["conditions"].get(condition, {})
        if isinstance(result.get("correct"), bool):
            scored.append(result)
    correct = sum(1 for result in scored if result["correct"])
    return {
        "n": len(scored),
        "correct": correct,
        "accuracy": (correct / len(scored)) if scored else None,
    }


def _slice_summary(rows: list[dict[str, Any]], condition: str, key: str) -> dict[str, Any]:
    by_value: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_value[str(row.get(key, "unknown"))].append(row)
    return {
        value: _accuracy(group, condition)
        for value, group in sorted(by_value.items())
    }


def _delta_table(
    left: dict[str, Any],
    right: dict[str, Any],
) -> dict[str, Any]:
    out = {}
    for key in sorted(set(left) | set(right)):
        l_acc = left.get(key, {}).get("accuracy")
        r_acc = right.get(key, {}).get("accuracy")
        out[key] = {
            "left_accuracy": l_acc,
            "right_accuracy": r_acc,
            "delta": (l_acc - r_acc) if l_acc is not None and r_acc is not None else None,
            "n_left": left.get(key, {}).get("n", 0),
            "n_right": right.get(key, {}).get("n", 0),
        }
    return out


def _build_summary(rows: list[dict[str, Any]], conditions: list[str]) -> dict[str, Any]:
    overall = {cond: _accuracy(rows, cond) for cond in conditions}
    by_qtype = {cond: _slice_summary(rows, cond, "question_type") for cond in conditions}
    by_benefit = {cond: _slice_summary(rows, cond, "bbox_benefit") for cond in conditions}

    deltas = {}
    if "B" in conditions and "D" in conditions:
        deltas["B-D"] = {
            "overall": (
                overall["B"]["accuracy"] - overall["D"]["accuracy"]
                if overall["B"]["accuracy"] is not None and overall["D"]["accuracy"] is not None
                else None
            ),
            "by_qtype": _delta_table(by_qtype["B"], by_qtype["D"]),
            "by_benefit": _delta_table(by_benefit["B"], by_benefit["D"]),
        }
    if "C" in conditions and "D" in conditions:
        deltas["C-D"] = {
            "overall": (
                overall["C"]["accuracy"] - overall["D"]["accuracy"]
                if overall["C"]["accuracy"] is not None and overall["D"]["accuracy"] is not None
                else None
            ),
            "by_qtype": _delta_table(by_qtype["C"], by_qtype["D"]),
            "by_benefit": _delta_table(by_benefit["C"], by_benefit["D"]),
        }
    if "BR" in conditions and "B" in conditions:
        deltas["BR-B"] = {
            "overall": (
                overall["BR"]["accuracy"] - overall["B"]["accuracy"]
                if overall["BR"]["accuracy"] is not None and overall["B"]["accuracy"] is not None
                else None
            ),
            "by_qtype": _delta_table(by_qtype["BR"], by_qtype["B"]),
            "by_benefit": _delta_table(by_benefit["BR"], by_benefit["B"]),
        }

    return {
        "overall": overall,
        "by_qtype": by_qtype,
        "by_benefit": by_benefit,
        "deltas": deltas,
    }


def _fmt_acc(value: float | None) -> str:
    return "NA" if value is None else f"{value:.1%}"


def _print_summary(summary: dict[str, Any], conditions: list[str]) -> None:
    print("\n=== Overall ===")
    for cond in conditions:
        s = summary["overall"][cond]
        print(f"  {cond:>2}: acc={_fmt_acc(s['accuracy'])}  n={s['n']}  correct={s['correct']}")

    print("\n=== Deltas ===")
    for name, payload in summary["deltas"].items():
        print(f"  {name:>4}: {_fmt_acc(payload['overall'])}")

    print("\n=== Per-qtype accuracies ===")
    qtypes = sorted({
        qtype
        for cond in conditions
        for qtype in summary["by_qtype"].get(cond, {})
    })
    print("  qtype".ljust(28) + " ".join(cond.rjust(9) for cond in conditions))
    for qtype in qtypes:
        vals = [
            _fmt_acc(summary["by_qtype"].get(cond, {}).get(qtype, {}).get("accuracy")).rjust(9)
            for cond in conditions
        ]
        print(f"  {qtype[:25].ljust(26)}" + " ".join(vals))

    print("\n=== Per-benefit accuracies ===")
    benefits = sorted({
        benefit
        for cond in conditions
        for benefit in summary["by_benefit"].get(cond, {})
    })
    print("  benefit".ljust(18) + " ".join(cond.rjust(9) for cond in conditions))
    for benefit in benefits:
        vals = [
            _fmt_acc(summary["by_benefit"].get(cond, {}).get(benefit, {}).get("accuracy")).rjust(9)
            for cond in conditions
        ]
        print(f"  {benefit[:15].ljust(16)}" + " ".join(vals))


@app.function(
    image=image,
    volumes=VOLUMES,
    gpu="H100",
    timeout=24 * 60 * 60,
    secrets=[hf_secret],
)
def eval_z1_z2_qtype_rr(
    conditions: str = "D,C,B,BR",
    max_examples: int = 0,
    batch_size: int = 4,
    max_new_tokens: int = 512,
    do_sample: bool = False,
) -> dict:
    from PIL import Image
    from tqdm.auto import tqdm

    from lib.models import load_adapter, qwen_generate_batch

    conds = _normalize_conditions(conditions)
    if not conds:
        raise ValueError("At least one condition must be requested.")

    print(f"Loading qtype RR dev set: {Paths.QTYPE_RR_DEV}")
    entries = load_qtype_json(Paths.QTYPE_RR_DEV)
    rows = _prepare_examples(entries, max_examples=max_examples)
    print(f"Prepared {len(rows)} examples; conditions={conds}")

    print("Loading base Qwen (no adapter).")
    model, processor = load_adapter(
        adapter_dir=None,
        min_pixels=256 * 28 * 28,
        max_pixels=1280 * 28 * 28,
    )

    valid_letters = {"A", "B", "C", "D"}
    for cond in conds:
        print(f"\n=== Running condition {cond} ===")
        for start in tqdm(range(0, len(rows), batch_size), desc=f"condition {cond}"):
            chunk = rows[start:start + batch_size]
            images = []
            prompts = []
            active_rows = []

            for row in chunk:
                prompt = _build_prompt(cond, row["question"], row["evidence"])
                row["conditions"].setdefault(cond, {"prompt": prompt})
                if not os.path.exists(row["image_path"]):
                    row["conditions"][cond].update({
                        "response": "",
                        "pred": None,
                        "correct": None,
                        "error": "image_missing",
                    })
                    continue
                try:
                    pil_image = Image.open(row["image_path"]).convert("RGB")
                except Exception as exc:  # noqa: BLE001
                    row["conditions"][cond].update({
                        "response": "",
                        "pred": None,
                        "correct": None,
                        "error": f"image_open_failed: {exc}",
                    })
                    continue

                images.append(pil_image)
                prompts.append(prompt)
                active_rows.append(row)

            if not active_rows:
                continue

            responses = qwen_generate_batch(
                model,
                processor,
                images,
                prompts,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
            )
            for row, response in zip(active_rows, responses):
                pred = parse_mcq_letter(response, valid_letters)
                pred = None if pred == "?" else pred
                gt = row["gt"]
                row["conditions"][cond].update({
                    "response": response,
                    "pred": pred,
                    "correct": (pred == gt) if pred else None,
                    "response_len": len(response),
                    "error": None,
                })

    summary = _build_summary(rows, conds)
    payload = {
        "config": {
            "dataset": Paths.QTYPE_RR_DEV,
            "split": "dev",
            "model": "Qwen/Qwen2.5-VL-7B-Instruct",
            "adapter_dir": None,
            "conditions": conds,
            "max_examples": max_examples,
            "batch_size": batch_size,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
        },
        "summary": summary,
        "rows": rows,
    }
    out_path = write_results_json(
        RESULTS_DIR,
        f"z1_z2_qtype_rr_results_n{len(rows)}.json",
        payload,
    )
    print(f"\nSaved results -> {out_path}")
    _print_summary(summary, conds)
    return {"out_path": out_path, "summary": summary}


@app.local_entrypoint()
def main(
    conditions: str = "D,C,B,BR",
    gpu: str = "H100",
    max_examples: int = 0,
    batch_size: int = 4,
    max_new_tokens: int = 512,
    do_sample: bool = False,
):
    result = eval_z1_z2_qtype_rr.with_options(gpu=gpu).remote(
        conditions=conditions,
        max_examples=max_examples,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
    )
    print(json.dumps(result, indent=2))
