"""Bbox citation detection utilities — single source of truth across train + eval.

Lifted from CS_231N_Qwen_SFT_2.ipynb so V* and LGT eval count bbox emissions
identically. The primary signal is well-formed Qwen-native grounding:

    <|object_ref_start|>label<|object_ref_end|><|box_start|>(x1,y1),(x2,y2)<|box_end|>

If the model only emits a raw <|box_start|> token without the matching close
(common at sequence end), we fall back to counting that. Non-Qwen ablations
(XML / bracket / paren pair) are the last resort.
"""
from __future__ import annotations

import re
from collections import Counter


_BOX_START_TOKEN = "<|box_start|>"
_OBJ_REF_TOKEN = "<|object_ref_start|>"

QWEN_BOX_RE = re.compile(
    r"<\|object_ref_start\|>.*?<\|object_ref_end\|>\s*"
    r"<\|box_start\|>\s*\(?\d+\s*,\s*\d+\)?\s*,?\s*"
    r"\(?\d+\s*,\s*\d+\)?\s*<\|box_end\|>",
    re.IGNORECASE | re.DOTALL,
)
QWEN_BOX_TOKEN_RE = re.compile(
    r"<\|box_start\|>|<\|box_end\|>|<\|object_ref_start\|>", re.IGNORECASE
)
XML_BOX_RE = re.compile(r"<box\b[^>]*>.*?</box>", re.IGNORECASE | re.DOTALL)
CANNED_BBOX_RE = re.compile(
    r"<bbox>\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*</bbox>",
    re.IGNORECASE,
)
BRACKET_XYXY_RE = re.compile(
    r"\[\s*\d{1,4}\s*,\s*\d{1,4}\s*,\s*\d{1,4}\s*,\s*\d{1,4}\s*\]"
)
PAREN_PAIR_BOX_RE = re.compile(
    r"\(\s*\d{1,4}\s*,\s*\d{1,4}\s*\)\s*,\s*\(\s*\d{1,4}\s*,\s*\d{1,4}\s*\)"
)


def count_bbox_citations_in_text(text: str) -> int:
    if not isinstance(text, str) or not text:
        return 0
    qwen_structured = len(QWEN_BOX_RE.findall(text))
    if qwen_structured:
        return qwen_structured
    qwen_box_starts = text.count(_BOX_START_TOKEN)
    if qwen_box_starts:
        return qwen_box_starts
    return (
        len(XML_BOX_RE.findall(text))
        + len(CANNED_BBOX_RE.findall(text))
        + len(BRACKET_XYXY_RE.findall(text))
        + len(PAREN_PAIR_BOX_RE.findall(text))
    )


def has_bbox_in_text(text: str) -> bool:
    return count_bbox_citations_in_text(text) > 0


def detect_degenerate_loop(text: str, threshold: int = 5) -> bool:
    """True if any single <|box_start|>...<|box_end|> span repeats >= threshold."""
    if not isinstance(text, str) or not text:
        return False
    spans = re.findall(r"<\|box_start\|>[^<]*<\|box_end\|>", text)
    if len(spans) < threshold:
        return False
    return max(Counter(spans).values()) >= threshold
