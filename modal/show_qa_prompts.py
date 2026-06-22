"""
show_qa_prompts.py

Loads one or more examples from lgt_qtype_region_relation_dev.json, renders the
full prompt + realistic assistant content for each of the four training-data
methods, and writes a markdown report with annotated images.

  1. LGT Baseline      — original free-form trace from LongGroundedThoughts_full.jsonl
  2. LGT Bbox Inject   — method-1 trace with <bbox> tags injected post-hoc
  3. LGT Bbox Regen    — user prompt includes a Detected objects: block;
                         Qwen2.5-VL-7B-Instruct regenerates the trace (Modal GPU)
  4. LGT QType-RR      — structured trace from actual qtype-rr data (no generation)

Run:
    modal run show_qa_prompts.py
    modal run show_qa_prompts.py --index 3
    modal run show_qa_prompts.py --show-all
    modal run show_qa_prompts.py --index 0 --output-dir my_output
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import modal

# ── Modal app / image / volumes ───────────────────────────────────────────────

APP_NAME = "vlm-bounding-boxes"
app = modal.App(APP_NAME)

_volume       = modal.Volume.from_name("cs231n-data",      create_if_missing=True)
_adapters_vol = modal.Volume.from_name("cs231n-adapters",  create_if_missing=True)
_hf_cache_vol = modal.Volume.from_name("cs231n-hf-cache",  create_if_missing=True)

HF_CACHE_DIR = "/root/.cache/huggingface"
VOLUMES = {
    "/data":        _volume,
    "/adapters":    _adapters_vol,
    HF_CACHE_DIR:   _hf_cache_vol,
}

PINS = [
    "torch==2.5.1", "torchvision==0.20.1", "transformers==4.49.0",
    "peft>=0.12.0", "accelerate>=0.34.0", "datasets>=2.20.0",
    "qwen-vl-utils", "pillow", "huggingface_hub", "tqdm",
    "matplotlib", "numpy", "safetensors", "timm", "einops",
]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("fonts-dejavu-core")   # for labelled bbox rendering
    .pip_install(*PINS)
    .env({"HF_HOME": HF_CACHE_DIR})
)

hf_secret = modal.Secret.from_name("huggingface")

# ── Remote volume paths ───────────────────────────────────────────────────────

QWEN_MODEL_ID   = "Qwen/Qwen2.5-VL-7B-Instruct"
DATA_ROOT       = "/data"
DOCCI_IMAGE_DIR = f"{DATA_ROOT}/LongPerceptualThought/docci/images"
LGT_JSONL       = f"{DATA_ROOT}/LongPerceptualThought/LongGroundedThoughts_full.jsonl"
QTYPE_RR_DEV    = f"{DATA_ROOT}/qtype_region_relation/lgt_qtype_region_relation_dev.json"

# ── Local data path (for index validation in the local entrypoint) ────────────

LOCAL_DATA_PATH = (
    Path(__file__).parent
    / "cs231n_modal/modal_data/qtype_region_relation/lgt_qtype_region_relation_dev.json"
)

# ── Bbox helpers ──────────────────────────────────────────────────────────────

_SKIP_LABELS = {"item", "object", "thing", "items", "objects", "things"}
_PLURAL_RE   = re.compile(r"^(.+?)(s|es)$")

_BOX_COLORS = [
    "#FF3333", "#3366FF", "#33BB33", "#FF8800", "#9933FF", "#00BBBB",
]


def _label_variants(label: str) -> list[str]:
    label    = label.lower().strip()
    variants = {label}
    if not label.endswith("s"):
        variants.add(label + "s")
    m = _PLURAL_RE.match(label)
    if m:
        variants.add(m.group(1))
    return [v for v in variants if v]


def inject_bboxes(text: str, label_to_boxes: dict[str, list[list[float]]]) -> str:
    """Insert <bbox>x,y,x,y</bbox> after the first occurrence of each label."""
    labels = sorted(
        (lab for lab in label_to_boxes if lab not in _SKIP_LABELS),
        key=len, reverse=True,
    )
    for lab in labels:
        boxes = label_to_boxes[lab]
        tag   = "<bbox>" + ",".join(f"{int(c)}" for c in boxes[0]) + "</bbox>"
        for variant in _label_variants(lab):
            pattern = re.compile(r"\b" + re.escape(variant) + r"\b", re.IGNORECASE)
            m = pattern.search(text)
            if m:
                text = text[: m.end()] + " " + tag + text[m.end():]
                break
    return text


def format_detected_objects_block(detections: list) -> str:
    """Render a Detected objects: block for the regen user prompt."""
    if not detections:
        return "Detected objects: (none)"
    lines = ["Detected objects:"]
    for label, box in detections:
        x1, y1, x2, y2 = [int(round(c)) for c in box]
        lines.append(f"  - object: {label}, bbox: [{x1}, {y1}, {x2}, {y2}]")
    return "\n".join(lines)


# ── Parse detections from an existing QType-RR assistant trace ────────────────

_EVIDENCE_RE  = re.compile(
    r"Relevant visual evidence:\n(.*?)\n\nDerived spatial evidence:", re.DOTALL
)
_BBOX_LINE_RE = re.compile(r"\d+\.\s+(.+?):\s+<bbox>(\d+),(\d+),(\d+),(\d+)</bbox>")


def extract_detections_from_trace(assistant_text: str) -> list:
    """Return [[label, [x1,y1,x2,y2]], ...] from a QType-RR trace."""
    m = _EVIDENCE_RE.search(assistant_text)
    if not m:
        return []
    detections = []
    for line in m.group(1).splitlines():
        lm = _BBOX_LINE_RE.search(line)
        if lm:
            label = lm.group(1).strip()
            box   = [int(lm.group(i)) for i in range(2, 6)]
            detections.append([label, box])
    return detections


def extract_answer(assistant_text: str) -> str:
    m = re.search(r"<answer>\(([A-Z])\)</answer>", assistant_text)
    return m.group(1) if m else "?"


# ── Post-hoc bbox injection into the LGT baseline trace (method 2) ───────────

_THINK_RE      = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ANSWER_TAG_RE = re.compile(r"<answer>\([A-Z]\)</answer>")


def inject_into_trace(response: str, detections: list) -> str:
    """Post-hoc: inject <bbox> tags into the <think> block of a trace."""
    if not detections:
        return response
    label_to_boxes = {label: [box] for label, box in detections}
    think_m  = _THINK_RE.search(response)
    answer_m = _ANSWER_TAG_RE.search(response)
    if not think_m:
        return inject_bboxes(response, label_to_boxes)
    injected_think = inject_bboxes(think_m.group(1), label_to_boxes)
    answer_part    = answer_m.group(0) if answer_m else ""
    return f"<think>{injected_think}</think>\n{answer_part}".strip()


# ── Image annotation (runs inside Modal, returned as PNG bytes) ───────────────

def _annotate_image(pil_image, detections: list, max_dim: int = 1200) -> bytes:
    """Draw numbered bounding boxes on a (possibly resized) copy of the image.

    Returns PNG bytes suitable for embedding in a markdown report.
    """
    import io
    from PIL import Image, ImageDraw, ImageFont

    img   = pil_image.copy()
    w, h  = img.size
    scale = 1.0
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        img   = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18
        )
    except Exception:
        font = ImageFont.load_default()

    for i, (label, box) in enumerate(detections):
        color       = _BOX_COLORS[i % len(_BOX_COLORS)]
        x1, y1, x2, y2 = [int(c * scale) for c in box]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        text = f"{i + 1}. {label}"
        tx, ty = x1 + 4, y1 + 4
        # White outline for readability on any background
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            draw.text((tx + dx, ty + dy), text, fill="black", font=font)
        draw.text((tx, ty), text, fill=color, font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ── Single-sample inference (used inside the Modal function for method 3) ─────

def _qwen_generate(
    model, processor, pil_image, prompt: str, max_new_tokens: int, system: str = ""
) -> str:
    import torch
    from qwen_vl_utils import process_vision_info

    device   = next(model.parameters()).device
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": [
        {"type": "image", "image": pil_image},
        {"type": "text",  "text": prompt},
    ]})
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    img_inputs, vid_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=img_inputs, videos=vid_inputs, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=(
                processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
            ),
        )
    new_tokens = out_ids[:, inputs["input_ids"].shape[1]:]
    response   = processor.batch_decode(new_tokens, skip_special_tokens=False)[0].strip()
    response   = response.replace("<|im_end|>", "").strip()
    del inputs, out_ids, img_inputs, vid_inputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return response


# ── Modal function ────────────────────────────────────────────────────────────

@app.function(
    image=image,
    volumes=VOLUMES,
    gpu="L40S",
    timeout=2 * 60 * 60,
    secrets=[hf_secret],
)
def generate_traces(indices: list[int], max_new_tokens: int = 512) -> list[dict]:
    """For each index:
      - Look up the original LGT trace from LongGroundedThoughts_full.jsonl (method 1)
      - Generate method-3 response with Qwen (image + question + Detected objects block)
      - Return the qtype-rr trace as-is for method 4
      - Return annotated image bytes for the markdown report

    Method 2 is derived locally from method 1 via post-hoc bbox injection.

    Returns a list of dicts with keys:
        index, image_id, qtype, bbox_benefit,
        system, user_display, answer_letter, detections,
        method1_lgt_trace, method3_response, method4_response,
        annotated_image_bytes, error (optional)
    """
    import json
    import os
    import re as _re

    import torch
    from PIL import Image as PILImage
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    # ── Build LGT trace index: (image_stem, user_text_prefix) -> assistant ────
    print(f"Indexing LGT jsonl: {LGT_JSONL}")
    lgt_index: dict[tuple[str, str], str] = {}
    with open(LGT_JSONL, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry    = json.loads(line)
            imgs     = entry.get("images", [])
            if not imgs:
                continue
            stem     = os.path.splitext(os.path.basename(imgs[0]))[0]
            msgs_lgt = {m["role"]: m["content"] for m in entry.get("messages", [])}
            user_raw = msgs_lgt.get("user", "")
            user_txt = _re.sub(r"^<image>\s*", "", user_raw).strip()
            lgt_index[(stem, user_txt[:80])] = msgs_lgt.get("assistant", "")
    print(f"  {len(lgt_index)} LGT entries indexed")

    # ── Load qtype-rr data ────────────────────────────────────────────────────
    print(f"Loading qtype-rr data: {QTYPE_RR_DEV}")
    with open(QTYPE_RR_DEV, encoding="utf-8") as f:
        data = json.load(f)
    print(f"  {len(data)} examples")

    # ── Load model (needed only for method 3) ─────────────────────────────────
    print("Loading Qwen2.5-VL-7B-Instruct ...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(
        QWEN_MODEL_ID,
        min_pixels=256 * 28 * 28,
        max_pixels=512 * 28 * 28,
    )
    model.eval()
    print(f"  loaded on {next(model.parameters()).device}")

    results = []
    for idx in indices:
        if idx < 0 or idx >= len(data):
            print(f"  [idx={idx}] out of range, skipping")
            continue

        example = data[idx]
        msgs    = {m["role"]: m["content"] for m in example["messages"]}
        meta    = example.get("metadata", {})

        system             = msgs.get("system", "")
        user_raw           = msgs.get("user", "")
        assistant_qtype_rr = msgs.get("assistant", "")

        user_text    = _re.sub(r"^<image>\s*", "", user_raw).strip()
        user_display = _re.sub(r"^<image>\s*", "[image]\n\n", user_raw)

        detections    = extract_detections_from_trace(assistant_qtype_rr)
        answer_letter = extract_answer(assistant_qtype_rr)
        image_id      = str(meta.get("image_id", ""))

        lgt_key           = (image_id, user_text[:80])
        method1_lgt_trace = lgt_index.get(lgt_key, "(original LGT trace not found)")
        found_lgt         = lgt_key in lgt_index

        m1_answer = extract_answer(method1_lgt_trace)
        m4_answer = answer_letter  # ground truth from qtype-rr data
        print(f"  [idx={idx}] GT answer (M4): {m4_answer}")
        print(f"  [idx={idx}] M1 answer: {m1_answer} | {'CORRECT' if m1_answer == m4_answer else 'WRONG'}")

        image_path = os.path.join(DOCCI_IMAGE_DIR, f"{image_id}.jpg")
        if not os.path.exists(image_path):
            print(f"  [idx={idx}] image missing: {image_path}")
            results.append({
                "index": idx, "image_id": image_id,
                "qtype": meta.get("question_type", "?"),
                "bbox_benefit": meta.get("bbox_benefit", "?"),
                "system": system, "user_display": user_display,
                "answer_letter": answer_letter, "detections": detections,
                "method1_lgt_trace": method1_lgt_trace,
                "method3_response": "(image not found on volume)",
                "method4_response": assistant_qtype_rr,
                "annotated_image_bytes": None,
                "m1_answer": m1_answer,
                "m3_answer": "?",
                "error": "image_missing",
            })
            continue

        pil_image = PILImage.open(image_path).convert("RGB")

        # Annotate image with bounding boxes
        annotated_bytes = _annotate_image(pil_image, detections)

        # Generate method-3 response
        method3_prompt = user_text
        if detections:
            method3_prompt += "\n\n" + format_detected_objects_block(detections)
        print(f"  [idx={idx}] method 3 (regen) ...  lgt_found={found_lgt}")
        method3_response = _qwen_generate(
            model, processor, pil_image, method3_prompt, max_new_tokens, system=system
        )

        m3_answer = extract_answer(method3_response)
        print(f"  [idx={idx}] M3 answer: {m3_answer} | {'CORRECT' if m3_answer == m4_answer else 'WRONG'}")
        print(f"  [idx={idx}] done")
        results.append({
            "index": idx, "image_id": image_id,
            "qtype": meta.get("question_type", "?"),
            "bbox_benefit": meta.get("bbox_benefit", "?"),
            "system": system, "user_display": user_display,
            "answer_letter": answer_letter, "detections": detections,
            "method1_lgt_trace": method1_lgt_trace,
            "method3_response": method3_response,
            "method4_response": assistant_qtype_rr,
            "annotated_image_bytes": annotated_bytes,
            "m1_answer": m1_answer,
            "m3_answer": m3_answer,
        })

    return results


# ── Terminal display ───────────────────────────────────────────────────────────

DIVIDER = "=" * 72
SUBDIV  = "-" * 72

METHOD_LABELS = [
    "METHOD 1: LGT BASELINE (original free-form trace from LongGroundedThoughts)",
    "METHOD 2: LGT BBOX INJECT (post-hoc <bbox> tag insertion into method-1 trace)",
    "METHOD 3: LGT BBOX REGEN (Detected objects: in user prompt, Qwen regenerates)",
    "METHOD 4: LGT QTYPE-RR (structured trace — actual qtype-rr data format)",
]


def render_prompt(system: str, user: str, assistant: str) -> str:
    return (
        f"[SYSTEM]\n{system}\n\n"
        f"[USER]\n{user}\n\n"
        f"[ASSISTANT]\n{assistant}"
    )


def show_example(result: dict) -> None:
    """Print the four-method comparison to the terminal."""
    idx          = result["index"]
    image_id     = result["image_id"]
    qtype        = result["qtype"]
    bbox_benefit = result["bbox_benefit"]
    system       = result["system"]
    user_display = result["user_display"]
    detections   = result["detections"]
    m1           = result["method1_lgt_trace"]
    m3           = result["method3_response"]
    m4           = result["method4_response"]
    m2           = inject_into_trace(m1, detections)

    m3_user = user_display
    if detections:
        m3_user += "\n\n" + format_detected_objects_block(detections)

    gt           = result["answer_letter"]
    m1_answer    = result.get("m1_answer", extract_answer(m1))
    m2_answer    = extract_answer(m2)
    m3_answer    = result.get("m3_answer", extract_answer(m3))
    m4_answer    = gt

    def _correct(a: str) -> str:
        return "correct" if a == gt else f"WRONG (expected {gt})"

    print(DIVIDER)
    print(f"EXAMPLE {idx}  |  image: {image_id}  "
          f"|  qtype: {qtype}  |  bbox_benefit: {bbox_benefit}")
    print(DIVIDER)
    print("Detections: " + (", ".join(f"{l}:{b}" for l, b in detections) or "(none)"))
    if result.get("error"):
        print(f"WARNING: {result['error']}")
    print()
    print(f"Ground truth answer: ({gt})")
    print(f"  M1 extracted: ({m1_answer}) — {_correct(m1_answer)}")
    print(f"  M2 extracted: ({m2_answer}) — {_correct(m2_answer)}")
    print(f"  M3 extracted: ({m3_answer}) — {_correct(m3_answer)}")
    print(f"  M4 extracted: ({m4_answer}) — {_correct(m4_answer)}")
    print()

    for label, prompt in zip(METHOD_LABELS, [
        render_prompt(system, user_display, m1),
        render_prompt(system, user_display, m2),
        render_prompt(system, m3_user, m3),
        render_prompt(system, user_display, m4),
    ]):
        print(SUBDIV)
        print(label)
        print(SUBDIV)
        print(prompt)
        print()


# ── Markdown report ───────────────────────────────────────────────────────────

def _extract_answer_text(user_display: str, letter: str) -> str:
    """Return the choice text for the given answer letter (e.g. 'Angled slightly to the right')."""
    # Handles "A. text" and "(A) text" formats; takes the first line of the match.
    for pat in [rf"^{letter}\.\s+(.+)$", rf"^\({letter}\)\s+(.+)$"]:
        m = re.search(pat, user_display, re.MULTILINE)
        if m:
            return m.group(1).strip().split("\n")[0]
    return ""


def render_results_markdown(results: list[dict], output_dir: Path) -> Path:
    """Save annotated images and write a combined markdown report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = output_dir / "images"
    img_dir.mkdir(exist_ok=True)

    md = "# QA Prompt Methods — Comparison\n\n"
    md += "*Source: `lgt_qtype_region_relation_dev.json`*\n\n---\n\n"

    for result in results:
        idx          = result["index"]
        image_id     = result["image_id"]
        qtype        = result["qtype"]
        bbox_benefit = result["bbox_benefit"]
        system       = result["system"]
        user_display = result["user_display"]
        detections   = result["detections"]
        answer_letter = result["answer_letter"]
        m1 = result["method1_lgt_trace"]
        m3 = result["method3_response"]
        m4 = result["method4_response"]
        m2 = inject_into_trace(m1, detections)

        answer_text = _extract_answer_text(user_display, answer_letter)
        answer_full = (
            f"({answer_letter}) {answer_text}" if answer_text else f"({answer_letter})"
        )

        m3_user = user_display
        if detections:
            m3_user += "\n\n" + format_detected_objects_block(detections)

        # ── Section header ────────────────────────────────────────────────────
        md += f"## Example {idx} — `{image_id}`\n\n"
        md += (
            f"**Question type:** {qtype} &nbsp;|&nbsp; "
            f"**Bbox benefit:** {bbox_benefit}\n\n"
        )

        # ── Annotated image ───────────────────────────────────────────────────
        img_bytes = result.get("annotated_image_bytes")
        if img_bytes:
            img_fname = f"example_{idx:03d}_{image_id}.png"
            (img_dir / img_fname).write_bytes(img_bytes)
            md += f"![{image_id} with detections](images/{img_fname})\n\n"
        if result.get("error"):
            md += f"> ⚠️ **{result['error']}**\n\n"

        # ── Ground truth ──────────────────────────────────────────────────────
        md += f"> ✅ **Ground truth: {answer_full}**\n\n"

        # ── Detections table ──────────────────────────────────────────────────
        if detections:
            md += "| # | Object | Bounding box |\n"
            md += "|---|--------|--------------|\n"
            for i, (label, box) in enumerate(detections):
                md += f"| {i + 1} | {label} | {box} |\n"
            md += "\n"

        # ── System prompt (collapsed) ─────────────────────────────────────────
        md += "<details>\n<summary><strong>System prompt</strong></summary>\n\n"
        md += f"```\n{system}\n```\n\n</details>\n\n"

        # ── Four method sections ──────────────────────────────────────────────
        methods = [
            ("Method 1: LGT Baseline",
             "Original free-form trace from `LongGroundedThoughts_full.jsonl`.",
             user_display, m1),
            ("Method 2: LGT Bbox Inject",
             "Method-1 trace with `<bbox>` tags inserted post-hoc at entity mentions.",
             user_display, m2),
            ("Method 3: LGT Bbox Regen",
             "User prompt augmented with detected objects; Qwen2.5-VL regenerates the trace.",
             m3_user, m3),
            ("Method 4: LGT QType-RR",
             "Structured trace from `lgt_qtype_region_relation_dev.json` (question type + "
             "bbox evidence + derived spatial relations).",
             user_display, m4),
        ]

        m1_answer = result.get("m1_answer", extract_answer(m1))
        m2_answer = extract_answer(m2)
        m3_answer = result.get("m3_answer", extract_answer(m3))

        method_answers = [m1_answer, m2_answer, m3_answer, answer_letter]

        for (title, desc, user_msg, asst_msg), extracted in zip(methods, method_answers):
            correct     = extracted == answer_letter
            status_icon = "✅" if correct else "❌"
            md += f"### {title}\n\n"
            md += f"*{desc}*\n\n"
            md += (
                f"> {status_icon} **Extracted answer: ({extracted})** "
                f"{'— correct' if correct else f'— WRONG (GT: ({answer_letter}))'}\n\n"
            )
            md += "**User:**\n\n"
            md += f"```\n{user_msg}\n```\n\n"
            md += "**Assistant:**\n\n"
            md += f"```\n{asst_msg}\n```\n\n"

        md += "---\n\n"

    md_path = output_dir / "results.md"
    md_path.write_text(md, encoding="utf-8")
    return md_path


# ── Local entrypoint ──────────────────────────────────────────────────────────

@app.local_entrypoint()
def main(
    index: int = 0,
    count: int = 5,
    show_all: bool = False,
    max_new_tokens: int = 512,
    gpu: str = "L40S",
    output_dir: str = "show_qa_output",
):
    """Render real traces for each training method; write markdown + annotated images + JSON.

    Methods 1, 2, and 4 come from existing data (no model call).
    Method 3 is generated by Qwen2.5-VL-7B-Instruct on Modal GPU.

    By default runs 5 examples starting from --index (default 0).

    Examples:
        modal run show_qa_prompts.py
        modal run show_qa_prompts.py --index 3
        modal run show_qa_prompts.py --index 0 --count 10
        modal run show_qa_prompts.py --show-all
        modal run show_qa_prompts.py --index 5 --gpu H100 --output-dir my_report
    """
    with open(LOCAL_DATA_PATH, encoding="utf-8") as f:
        data = json.load(f)
    n = len(data)
    print(f"Loaded {n} examples from {LOCAL_DATA_PATH.name}")

    if show_all:
        indices = list(range(n))
    else:
        if index < 0 or index >= n:
            print(f"Error: index {index} out of range (0–{n-1})", file=sys.stderr)
            sys.exit(1)
        indices = list(range(index, min(index + count, n)))

    print(f"Running {len(indices)} example(s) on GPU={gpu} via Modal ...")
    results = generate_traces.with_options(gpu=gpu).remote(
        indices, max_new_tokens=max_new_tokens
    )

    for result in results:
        show_example(result)

    out_dir  = Path(output_dir)
    out_path = render_results_markdown(results, out_dir)

    # Save JSON (exclude raw image bytes which aren't JSON-serialisable)
    json_path = out_dir / "results.json"
    serializable = [
        {k: v for k, v in r.items() if k != "annotated_image_bytes"}
        for r in results
    ]
    json_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    print(f"\nMarkdown report → {out_path.resolve()}")
    print(f"JSON results    → {json_path.resolve()}")
    print(f"Images          → {(out_path.parent / 'images').resolve()}")
