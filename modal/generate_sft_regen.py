"""E1 SFT dataset generator — replace canned reasoning with Qwen2.5-VL-7B output.

The collaborator's qtype_region_relation JSON already contains bbox evidence and
spatial relations produced by the routing pipeline. This script keeps that evidence
and replaces only the hardcoded one-liner reasoning with genuine model-generated
reasoning conditioned on the image, question, and pre-computed evidence.

Two tiers:
  evidence    (qtype_used_bbox=True)  — prompt includes bbox evidence + relations
  vision_only (qtype_used_bbox=False) — prompt uses image + question only

Gates for evidence-tier entries:
  1. Predicted answer letter matches metadata.answer_letter
  2. No degenerate bbox loop (detect_degenerate_loop)
  3. At least one bbox citation in the reasoning (has_bbox_in_text)

Vision-only entries skip gate 3.

Outputs a new JSON file with an `assistant_regen` top-level field added to each
entry. The existing `messages` array is never modified so the collaborator can
slot in `assistant_regen` without data loss.

Usage:
    modal run modal/generate_sft_regen.py                          # train split
    modal run modal/generate_sft_regen.py --split dev
    modal run modal/generate_sft_regen.py --split dev --max-examples 20
    modal run modal/generate_sft_regen.py --split dev --prompt-option option3
    modal run modal/generate_sft_regen.py --split dev --keep-all-regens=False
    modal run modal/generate_sft_regen.py --split train --resume
    modal run modal/generate_sft_regen.py --split train --batch-size 16
"""
from __future__ import annotations

import json
import os
import re

from lib.app import VOLUMES, app, hf_secret, image, volume
from lib.bbox import detect_degenerate_loop, has_bbox_in_text
from lib.config import Paths
from lib.data import load_qtype_json
from lib.models import load_qwen, qwen_generate_batch

# ── Prompt templates ──────────────────────────────────────────────────────────

PROMPT_OPTIONS = ("option1", "option3")

EVIDENCE_REGEN_OPTION1_PROMPT_TEMPLATE = """{question_text}

The following visual evidence has already been extracted from the image:
---
{evidence_block}
---

Write your reasoning in <think>...</think> tags.

You must:
- Use the provided evidence.
- Copy at least one exact <bbox>x1,y1,x2,y2</bbox> string from the evidence block.
- Do not invent new bounding boxes.
- Explain why the correct option is right and why the others are wrong.
- End with <answer>(X)</answer>, where X is A, B, C, or D."""

VISION_ONLY_REGEN_OPTION1_PROMPT_TEMPLATE = """{question_text}

Question type: {question_type}

Write your reasoning in <think>...</think> tags. Examine the image carefully and explain which answer option is correct and why. End with <answer>(X)</answer> where X is A, B, C, or D."""

EVIDENCE_REGEN_OPTION3_PROMPT_TEMPLATE = """{question_text}

The correct answer is ({gold_letter}).

Visual evidence:
---
{evidence_block}
---

Write only the reasoning body that will go inside <think>...</think>.

Do not include <think> tags.
Do not include <answer> tags.
Copy at least one exact bbox string from the evidence block.
Do not invent new bboxes.
Use the evidence to justify why ({gold_letter}) is correct.
Briefly rule out the other options."""

VISION_ONLY_REGEN_OPTION3_PROMPT_TEMPLATE = """{question_text}

The correct answer is ({gold_letter}).
Question type: {question_type}

Write only the reasoning body that will go inside <think>...</think>.

Do not include <think> tags.
Do not include <answer> tags.
Use the image to justify why ({gold_letter}) is correct.
Briefly rule out the other options."""

# ── Regex helpers ─────────────────────────────────────────────────────────────

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>\s*\(?([A-Da-d])\)?\s*</answer>", re.IGNORECASE)

# Captures the evidence preamble (question-type + visual evidence + relations)
# up to but not including the "Reasoning:" label.
_EVIDENCE_BLOCK_RE = re.compile(
    r"<think>\s*(Question type:.*?)Reasoning:",
    re.DOTALL | re.IGNORECASE,
)


def _extract_evidence_block(assistant_content: str) -> str | None:
    m = _EVIDENCE_BLOCK_RE.search(assistant_content)
    return m.group(1).strip() if m else None


def _normalize_prompt_option(prompt_option: str) -> str:
    prompt_option = prompt_option.lower().strip()
    if prompt_option not in PROMPT_OPTIONS:
        raise ValueError(f"Unknown prompt_option '{prompt_option}'. Use one of {PROMPT_OPTIONS}.")
    return prompt_option


def _build_evidence_prompt(
    user_content: str,
    evidence_block: str,
    gold_letter: str,
    prompt_option: str,
) -> str:
    question_text = user_content.replace("<image>", "").strip()
    if prompt_option == "option3":
        return EVIDENCE_REGEN_OPTION3_PROMPT_TEMPLATE.format(
            question_text=question_text,
            evidence_block=evidence_block,
            gold_letter=gold_letter,
        )
    return EVIDENCE_REGEN_OPTION1_PROMPT_TEMPLATE.format(
        question_text=question_text,
        evidence_block=evidence_block,
    )


def _build_vision_only_prompt(
    user_content: str,
    question_type: str,
    gold_letter: str,
    prompt_option: str,
) -> str:
    question_text = user_content.replace("<image>", "").strip()
    if prompt_option == "option3":
        return VISION_ONLY_REGEN_OPTION3_PROMPT_TEMPLATE.format(
            question_text=question_text,
            question_type=question_type,
            gold_letter=gold_letter,
        )
    return VISION_ONLY_REGEN_OPTION1_PROMPT_TEMPLATE.format(
        question_text=question_text,
        question_type=question_type,
    )


def _parse_output(generated: str) -> tuple[str | None, str | None]:
    think_m = _THINK_RE.search(generated)
    answer_m = _ANSWER_RE.search(generated)
    think_body = think_m.group(1).strip() if think_m else None
    answer_letter = answer_m.group(1).upper() if answer_m else None
    return think_body, answer_letter


def _parse_generated(
    generated: str,
    gold_letter: str,
    prompt_option: str,
) -> tuple[str | None, str | None]:
    if prompt_option != "option3":
        return _parse_output(generated)
    think_m = _THINK_RE.search(generated)
    think_body = think_m.group(1).strip() if think_m else generated.strip()
    think_body = _ANSWER_RE.sub("", think_body).strip()
    if not think_body:
        return None, None
    return think_body, gold_letter.upper()


def _apply_gates(
    think_body: str | None,
    answer_letter: str | None,
    gold_letter: str,
    is_evidence_tier: bool,
) -> tuple[bool, str | None]:
    if think_body is None or answer_letter is None:
        return False, "parse_failure"
    if answer_letter != gold_letter.upper():
        return False, "answer_mismatch"
    if detect_degenerate_loop(think_body):
        return False, "degenerate"
    if is_evidence_tier and not has_bbox_in_text(think_body):
        return False, "no_bbox"
    return True, None


def _reconstruct_assistant(think_body: str, answer_letter: str) -> str:
    return f"<think>\n{think_body}\n</think>\n<answer>({answer_letter})</answer>"


def _split_to_paths(split: str) -> tuple[str, str]:
    split = split.lower()
    src = {"train": Paths.QTYPE_RR_TRAIN, "dev": Paths.QTYPE_RR_DEV, "test": Paths.QTYPE_RR_TEST}.get(split)
    dst = {"train": Paths.QTYPE_RR_REGEN_TRAIN, "dev": Paths.QTYPE_RR_REGEN_DEV, "test": Paths.QTYPE_RR_REGEN_TEST}.get(split)
    if src is None:
        raise ValueError(f"Unknown split '{split}'. Use train/dev/test.")
    return src, dst


def _apply_prompt_option_to_output_path(dst_path: str, prompt_option: str) -> str:
    if prompt_option == "option1":
        return dst_path
    stem, ext = os.path.splitext(dst_path)
    return f"{stem}_{prompt_option}{ext or '.json'}"


# ── Modal function ────────────────────────────────────────────────────────────

@app.function(
    image=image,
    volumes=VOLUMES,
    gpu="H100",
    timeout=24 * 60 * 60,
    secrets=[hf_secret],
)
def generate_regen(
    split: str = "train",
    max_examples: int = 0,
    batch_size: int = 4,
    checkpoint_every: int = 500,
    resume: bool = False,
    max_new_tokens: int = 512,
    keep_all_regens: bool = True,
    prompt_option: str = "option1",
) -> dict:
    """Generate E1 regen dataset for one split. Returns a stats dict."""
    from PIL import Image as PILImage

    prompt_option = _normalize_prompt_option(prompt_option)
    src_path, dst_path = _split_to_paths(split)
    dst_path = _apply_prompt_option_to_output_path(dst_path, prompt_option)
    partial_path = dst_path.replace(".json", "_partial.json")

    print(f"Loading {src_path} ...")
    entries = load_qtype_json(src_path)
    if max_examples > 0:
        entries = entries[:max_examples]
    print(f"  {len(entries)} entries to process.")

    # Resume from partial checkpoint if requested
    start_idx = 0
    if resume and os.path.exists(partial_path):
        with open(partial_path) as f:
            existing = json.load(f)
        done = sum(1 for e in existing if "assistant_regen" in e)
        if 0 < done <= len(entries):
            for i, saved in enumerate(existing[:done]):
                entries[i] = saved
            start_idx = done
            print(f"  Resuming from checkpoint: {done} entries already processed.")

    print("Loading Qwen2.5-VL-7B-Instruct ...")
    model, processor = load_qwen(
        min_pixels=256 * 28 * 28,
        max_pixels=512 * 28 * 28,
    )

    stats: dict = {
        "total": len(entries),
        "skipped_start": start_idx,
        "evidence_attempted": 0,
        "evidence_kept": 0,
        "vision_only_attempted": 0,
        "vision_only_kept": 0,
        "drop_reasons": {},
        "would_drop_reasons": {},
        "keep_all_regens": keep_all_regens,
        "prompt_option": prompt_option,
    }

    # ── Batch accumulator ─────────────────────────────────────────────────────
    # Each item: (entry, prompt, pil_image, is_evidence_tier, gold_letter)
    batch: list[tuple] = []
    last_ckpt_at = start_idx

    def _flush_batch() -> None:
        if not batch:
            return
        imgs   = [b[2] for b in batch]
        prompts = [b[1] for b in batch]
        gen_list = qwen_generate_batch(
            model, processor, imgs, prompts, max_new_tokens=max_new_tokens
        )
        for (entry, _, _, is_ev, gold_letter), generated in zip(batch, gen_list):
            think_body, ans = _parse_generated(generated, gold_letter, prompt_option)
            gate_passed, reason = _apply_gates(think_body, ans, gold_letter, is_ev)
            kept = keep_all_regens or gate_passed
            tier = "evidence" if is_ev else "vision_only"
            entry["metadata"]["regen_tier"] = tier
            entry["metadata"]["regen_kept"] = kept
            entry["metadata"]["regen_drop_reason"] = None if kept else reason
            entry["metadata"]["regen_gate_passed"] = gate_passed
            entry["metadata"]["regen_gate_drop_reason"] = reason
            entry["metadata"]["regen_prompt_option"] = prompt_option
            if kept:
                if think_body is not None and ans is not None:
                    entry["assistant_regen"] = _reconstruct_assistant(think_body, ans)
                else:
                    entry["assistant_regen"] = generated
                if is_ev:
                    stats["evidence_kept"] += 1
                else:
                    stats["vision_only_kept"] += 1
                if not gate_passed:
                    stats["would_drop_reasons"][reason] = stats["would_drop_reasons"].get(reason, 0) + 1
            else:
                entry["assistant_regen"] = None
                stats["drop_reasons"][reason] = stats["drop_reasons"].get(reason, 0) + 1
        batch.clear()

    # ── Main loop ─────────────────────────────────────────────────────────────
    for i, entry in enumerate(entries):
        if i < start_idx:
            continue

        meta = entry.get("metadata", {})
        is_evidence_tier = bool(meta.get("qtype_used_bbox", False))
        gold_letter = str(meta.get("answer_letter", "")).upper().strip()
        image_id = meta.get("image_id", "")
        qtype = meta.get("question_type", "other_or_unclear")

        user_content = entry["messages"][1]["content"]
        assistant_content = entry["messages"][2]["content"]

        # Build prompt — handle malformed entries immediately (no GPU needed)
        if is_evidence_tier:
            evidence_block = _extract_evidence_block(assistant_content)
            if evidence_block is None:
                entry["assistant_regen"] = None
                entry["metadata"].update(regen_tier="evidence", regen_kept=False, regen_drop_reason="parse_failure")
                stats["evidence_attempted"] += 1
                stats["drop_reasons"]["parse_failure"] = stats["drop_reasons"].get("parse_failure", 0) + 1
                continue
            prompt = _build_evidence_prompt(user_content, evidence_block, gold_letter, prompt_option)
            stats["evidence_attempted"] += 1
        else:
            prompt = _build_vision_only_prompt(user_content, qtype, gold_letter, prompt_option)
            stats["vision_only_attempted"] += 1

        # Load image — skip missing images without consuming GPU
        image_path = os.path.join(Paths.DOCCI_IMAGE_DIR, f"{image_id}.jpg")
        if not os.path.exists(image_path):
            entry["assistant_regen"] = None
            entry["metadata"].update(
                regen_tier="evidence" if is_evidence_tier else "vision_only",
                regen_kept=False,
                regen_drop_reason="image_missing",
            )
            stats["drop_reasons"]["image_missing"] = stats["drop_reasons"].get("image_missing", 0) + 1
            continue

        pil_image = PILImage.open(image_path).convert("RGB")
        batch.append((entry, prompt, pil_image, is_evidence_tier, gold_letter))

        # Flush when batch is full
        if len(batch) >= batch_size:
            _flush_batch()

        # Checkpoint after processing checkpoint_every entries
        if i + 1 - last_ckpt_at >= checkpoint_every:
            _flush_batch()  # ensure pending results are in entries before saving
            os.makedirs(os.path.dirname(partial_path), exist_ok=True)
            with open(partial_path, "w", encoding="utf-8") as f:
                json.dump(entries, f, ensure_ascii=False)
            volume.commit()
            last_ckpt_at = i + 1
            ev_rate = stats["evidence_kept"] / max(stats["evidence_attempted"], 1) * 100
            vo_rate = stats["vision_only_kept"] / max(stats["vision_only_attempted"], 1) * 100
            print(
                f"  [{i+1}/{len(entries)}] evidence keep={ev_rate:.1f}%  "
                f"vision_only keep={vo_rate:.1f}%  drops={stats['drop_reasons']}"
            )

    # Flush any remaining partial batch
    _flush_batch()

    # Write final output
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    with open(dst_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False)
    volume.commit()

    ev_rate = stats["evidence_kept"] / max(stats["evidence_attempted"], 1) * 100
    vo_rate = stats["vision_only_kept"] / max(stats["vision_only_attempted"], 1) * 100
    print(f"\n=== Done ({split} split) ===")
    print(f"  Evidence tier:    {stats['evidence_kept']}/{stats['evidence_attempted']} kept ({ev_rate:.1f}%)")
    print(f"  Vision-only tier: {stats['vision_only_kept']}/{stats['vision_only_attempted']} kept ({vo_rate:.1f}%)")
    print(f"  Prompt option: {prompt_option}")
    print(f"  Drop reasons: {stats['drop_reasons']}")
    if keep_all_regens:
        print(f"  Would-drop reasons under strict gates: {stats['would_drop_reasons']}")
    print(f"  Output: {dst_path}")
    return stats


# ── Local entrypoint ──────────────────────────────────────────────────────────

@app.local_entrypoint()
def main(
    split: str = "train",
    max_examples: int = 0,
    batch_size: int = 4,
    checkpoint_every: int = 500,
    resume: bool = False,
    max_new_tokens: int = 512,
    keep_all_regens: bool = True,
    prompt_option: str = "option1",
):
    """Generate E1 regen SFT dataset for the specified split.

    Examples:
        modal run modal/generate_sft_regen.py --split dev --max-examples 20
        modal run modal/generate_sft_regen.py --split dev --prompt-option option3
        modal run modal/generate_sft_regen.py --split train --batch-size 16
        modal run modal/generate_sft_regen.py --split train --resume
    """
    stats = generate_regen.remote(
        split=split,
        max_examples=max_examples,
        batch_size=batch_size,
        checkpoint_every=checkpoint_every,
        resume=resume,
        max_new_tokens=max_new_tokens,
        keep_all_regens=keep_all_regens,
        prompt_option=prompt_option,
    )
    print(f"\nFinal stats: {stats}")
