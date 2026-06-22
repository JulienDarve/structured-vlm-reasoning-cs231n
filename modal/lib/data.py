"""Training-data loaders, collation, and the shared bbox-metadata reader.

All paths are Volume-relative (see lib/config.py::Paths). Image resolution
prefers the `image_path` baked into the training pickle, but falls back to
joining `image_file` onto the DOCCI image root so the pickle stays portable
between Colab Drive paths and Modal Volume paths.

Per-benchmark dataset I/O lives in `modal/evals/<bench>.py`; this module is
intentionally limited to training plumbing plus `load_bbox_meta`, which is
consumed both during training (for ground-truth bbox augmentation) and by
downstream analyses.
"""
from __future__ import annotations

import json
import os
import pickle
import random
import re
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from .config import TrainConfig


_QWEN_BOX_COORDS_RE = re.compile(
    r"(<\|box_start\|>\s*)"
    r"\(?(\d+)\s*,\s*(\d+)\)?\s*,?\s*\(?(\d+)\s*,\s*(\d+)\)?"
    r"(\s*<\|box_end\|>)",
    re.IGNORECASE,
)


def rescale_bbox_citations(
    text: str,
    orig_w: int,
    orig_h: int,
    min_pixels: int,
    max_pixels: int,
) -> tuple[str, int]:
    """Rewrite Qwen <|box_start|>...<|box_end|> coords from original-image pixels
    to the frame Qwen's processor actually produces under (min_pixels, max_pixels).

    Qwen2.5-VL interprets bbox coords in the *resized* frame after smart_resize.
    DOCCI bbox metadata (and therefore the LGT augmented traces) ships in
    original-image pixel space, so any image larger than max_pixels needs its
    embedded coords rescaled before training.

    Returns (rewritten_text, n_substitutions). Idempotent only if called with
    the same scale factor; passing already-rescaled text + the same caps
    rescales again, so guard at the caller level.
    """
    from qwen_vl_utils import smart_resize

    if not text or orig_w <= 0 or orig_h <= 0:
        return text, 0

    resized_h, resized_w = smart_resize(
        orig_h, orig_w, factor=28, min_pixels=min_pixels, max_pixels=max_pixels
    )
    sx = resized_w / orig_w
    sy = resized_h / orig_h
    max_x = resized_w - 1
    max_y = resized_h - 1

    count = 0

    def _sub(m: re.Match) -> str:
        nonlocal count
        count += 1
        x1, y1, x2, y2 = (int(m.group(i)) for i in (2, 3, 4, 5))
        nx1 = max(0, min(max_x, round(x1 * sx)))
        ny1 = max(0, min(max_y, round(y1 * sy)))
        nx2 = max(0, min(max_x, round(x2 * sx)))
        ny2 = max(0, min(max_y, round(y2 * sy)))
        return f"{m.group(1)}({nx1},{ny1}),({nx2},{ny2}){m.group(6)}"

    return _QWEN_BOX_COORDS_RE.sub(_sub, text), count


GENERIC_LABEL_DENYLIST = {
    "object", "objects", "thing", "things", "item", "items", "person", "people",
    "animal", "animals", "face", "faces", "hand", "hands", "background",
    "foreground", "image", "photo", "picture", "scene", "area",
}
MIN_BOX_AREA_PX = 400
MAX_BOX_AREA_FRAC = 0.80


# ── Training data ────────────────────────────────────────────────────────────

def load_qtype_json(path: str) -> list[dict]:
    """Load a qtype_region_relation JSON file (list of ShareGPT-format dicts)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_training_pickle(pickle_path: str) -> list[dict]:
    with open(pickle_path, "rb") as f:
        rows = pickle.load(f)
    return rows


def resolve_image_path(entry: dict, image_root: str) -> str:
    """Prefer the pickle's image_path; fall back to image_root/image_file.
    This keeps the pickle compatible across Colab Drive and Modal Volume layouts.
    """
    candidate = entry.get("image_path")
    if isinstance(candidate, str) and os.path.exists(candidate):
        return candidate
    fname = entry.get("image_file")
    if not isinstance(fname, str) or not fname:
        raise FileNotFoundError(f"No image_file in entry: keys={list(entry.keys())}")
    return os.path.join(image_root, os.path.basename(fname))


def build_training_inputs(
    processor,
    image,
    user_text: str,
    asst_text: str,
    max_seq_len: int,
    device: str,
):
    """Tokenize (image, user, assistant) into one sequence with labels masked
    to -100 everywhere except the assistant response. Identical masking to
    CS_231N_Qwen_SFT_2.ipynb so loss values are directly comparable."""
    from qwen_vl_utils import process_vision_info

    full_msgs = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": user_text},
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": asst_text}]},
    ]
    prompt_msgs = [full_msgs[0]]

    full_text = processor.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False
    )
    prompt_text = processor.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )

    image_inputs, video_inputs = process_vision_info(full_msgs)
    full_inputs = processor(
        text=[full_text], images=image_inputs, videos=video_inputs,
        return_tensors="pt", truncation=True, max_length=max_seq_len,
    )
    prompt_inputs = processor(
        text=[prompt_text], images=image_inputs, videos=video_inputs,
        return_tensors="pt",
    )
    prompt_len = prompt_inputs["input_ids"].shape[1]

    labels = full_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is not None:
        labels[full_inputs["input_ids"] == pad_id] = -100
    full_inputs["labels"] = labels
    return {k: v.to(device) for k, v in full_inputs.items()}


def iter_training_examples(
    rows: list[dict],
    cfg: "TrainConfig",
    epoch: int,
    image_root: str,
) -> Iterator[tuple[int, dict]]:
    """Yield (original_index, row) tuples in a per-epoch deterministic order."""
    order = list(range(len(rows)))
    random.Random(cfg.seed + epoch).shuffle(order)
    for idx in order:
        yield idx, rows[idx]


# ── Bbox metadata (shared by training augmentation and analyses) ─────────────

def load_bbox_meta(bbox_json_path: str) -> dict[str, list[dict]]:
    with open(bbox_json_path) as f:
        bbox_records = json.load(f)

    bbox_by_image: dict[str, list[dict]] = {}
    for rec in bbox_records:
        fname = rec.get("filename") or os.path.basename(rec.get("image_path", ""))
        if not fname:
            continue
        img_w = rec.get("img_width") or 0
        img_h = rec.get("img_height") or 0
        img_area = (img_w or 1) * (img_h or 1)
        detections = []
        boxes = rec.get("bboxes", [])
        labels = rec.get("bboxes_labels", [])
        scores = rec.get("bboxes_scores", [])
        if boxes and labels and len(boxes) == len(labels):
            if not scores or len(scores) != len(boxes):
                scores = [0.9] * len(boxes)
            for box, label, score in zip(boxes, labels, scores):
                if not label or not box or len(box) != 4:
                    continue
                if str(label).strip().lower() in GENERIC_LABEL_DENYLIST:
                    continue
                x1, y1, x2, y2 = (int(round(float(v))) for v in box)
                area = (x2 - x1) * (y2 - y1)
                if area < MIN_BOX_AREA_PX:
                    continue
                if img_area > 1 and area / img_area > MAX_BOX_AREA_FRAC:
                    continue
                detections.append({
                    "label": str(label).strip(),
                    "box": [x1, y1, x2, y2],
                    "score": float(score),
                })
        if detections:
            bbox_by_image[fname] = detections
    return bbox_by_image
