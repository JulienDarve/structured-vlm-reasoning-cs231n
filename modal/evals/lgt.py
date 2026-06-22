"""Held-out LGT eval.

The LGT JSONL + DOCCI images live on the cs231n-data volume already (uploaded
via `modal/upload_data.py`), so this module does not download anything — it
just filters out images that appear in the training pickle and scores Qwen
on the remainder.
"""
from __future__ import annotations

import json
import os
import random
import re

from lib.app import VOLUMES, app, hf_secret, image
from lib.config import EvalConfig, Paths

from ._common import write_results_json


# ── Dataset I/O + parsers ────────────────────────────────────────────────────

_IMAGE_TAG_RE = re.compile(r"<image>\s*", re.IGNORECASE)


def strip_image_tag(text: str) -> str:
    return _IMAGE_TAG_RE.sub("", text).strip()


_ANSWER_PATTERNS = [
    re.compile(r"<answer>\s*[\(\[]?\s*([A-D])\s*[\)\.\]]?\s*</answer>", re.I),
    re.compile(r"(?:correct\s+)?answer\s*(?:is|:)\s*[\(\[]?\s*([A-D])\b", re.I),
]


def parse_answer_letter(text: str) -> str | None:
    if not text:
        return None
    for pat in _ANSWER_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).upper()
    m = re.match(r"^\s*[\(\[]?\s*([A-D])\s*[\)\.\]]", text.strip(), re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"[\(\[]([A-D])[\)\]]", text[-400:], re.I)
    if m:
        return m.group(1).upper()
    matches = re.findall(r"(?<!\w)([A-D])(?!\w)", text[-200:])
    if matches:
        return matches[-1].upper()
    return None


def load_lgt_eval_data(
    jsonl_path: str,
    image_root: str,
    trained_image_files: set[str],
    n: int,
    seed: int,
) -> list[dict]:
    """Return up to `n` held-out LGT examples whose images are not in the train set."""
    rows: list[dict] = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            img = os.path.basename(entry["images"][0])
            if img in trained_image_files:
                continue
            msgs = {m["role"]: m["content"] for m in entry["messages"]}
            gt = parse_answer_letter(msgs.get("assistant", ""))
            if not gt:
                continue
            img_path = os.path.join(image_root, img)
            if not os.path.exists(img_path):
                continue
            rows.append({
                "image_file": img,
                "image_path": img_path,
                "user_text": strip_image_tag(msgs["user"]),
                "gt": gt,
            })
    if len(rows) < n:
        return rows
    return random.Random(seed).sample(rows, n)


# ── Modal eval function ──────────────────────────────────────────────────────

@app.function(
    image=image,
    gpu="L40S",
    timeout=6 * 60 * 60,
    volumes=VOLUMES,
    secrets=[hf_secret],
)
def eval_lgt(cfg: EvalConfig) -> dict:
    """Held-out LGT eval. Excludes images present in the training pickle."""
    import pickle

    import numpy as np
    from PIL import Image
    from tqdm.auto import tqdm
    from transformers import AutoTokenizer

    from lib.bbox import count_bbox_citations_in_text, detect_degenerate_loop
    from lib.models import QWEN_MODEL_ID, load_adapter, qwen_generate

    label = cfg.adapter_suffix or "base"
    adapter_dir = Paths.adapter(cfg.adapter_suffix) if cfg.adapter_suffix else None
    print(f"Loading model: {adapter_dir or 'base Qwen (no adapter)'}")
    model, processor = load_adapter(
        adapter_dir,
        min_pixels=cfg.qwen_min_pixels,
        max_pixels=cfg.qwen_max_pixels,
    )

    # Training pickle is needed only to extract trained image filenames for
    # the held-out filter — the assistant text is not used at eval time.
    with open(Paths.TRAIN_PICKLE, "rb") as f:
        train_rows = pickle.load(f)
    trained_image_files = {r["image_file"] for r in train_rows}
    print(f"Trained-image set: {len(trained_image_files)}")

    eval_set = load_lgt_eval_data(
        jsonl_path=Paths.LGT_JSONL,
        image_root=Paths.DOCCI_IMAGE_DIR,
        trained_image_files=trained_image_files,
        n=cfg.n_lgt,
        seed=cfg.seed,
    )
    print(f"Held-out eval set: {len(eval_set)}")
    if not eval_set:
        raise RuntimeError(
            "No held-out LGT examples with parseable ground-truth answers were "
            "found. Check the LGT JSONL schema and parse_answer_letter()."
        )

    rows = []
    for ex in tqdm(eval_set, desc="LGT"):
        try:
            img = Image.open(ex["image_path"]).convert("RGB")
        except Exception as e:  # noqa: BLE001
            print(f"  skip {ex['image_file']}: {e}")
            continue
        prompt = ex["user_text"]
        response = qwen_generate(
            model, processor, img, prompt,
            max_new_tokens=cfg.max_new_tokens, do_sample=cfg.do_sample,
        )
        n_boxes = count_bbox_citations_in_text(response)
        pred = parse_answer_letter(response)
        rows.append({
            "image_file": ex["image_file"],
            "question": prompt,
            "gt": ex["gt"],
            "pred": pred,
            "correct": (pred == ex["gt"]) if pred else None,
            "response": response,
            "response_len": len(response),
            "n_bbox_citations": n_boxes,
            "has_bbox": n_boxes > 0,
            "degenerate_loop": detect_degenerate_loop(response),
        })

    n = len(rows)

    no_pred = sum(r["pred"] is None for r in rows)
    scored = [r for r in rows if r["pred"] is not None]
    total = len(scored)
    correct = sum(r["correct"] for r in scored)
    if n and total == 0:
        raise RuntimeError(
            "LGT eval produced no parseable model predictions; refusing to "
            "report accuracy over zero scored examples."
        )

    tok = AutoTokenizer.from_pretrained(QWEN_MODEL_ID)
    resp_tokens = [len(tok.encode(r["response"])) for r in rows if r["response"]]
    resp_chars = [r["response_len"] for r in rows if r["response"]]

    summary = {
        "n": n,
        "n_with_bbox": sum(r["has_bbox"] for r in rows),
        "bbox_rate": (sum(r["has_bbox"] for r in rows) / n) if n else 0.0,
        "total_citations": sum(r["n_bbox_citations"] for r in rows),
        "avg_citations": (sum(r["n_bbox_citations"] for r in rows) / n) if n else 0.0,
        "degenerate_loops": sum(r["degenerate_loop"] for r in rows),
        "n_gt": n,
        "n_unparseable": no_pred,
        "accuracy": (correct / total) if total else None,
        "correct": correct,
        "total": total,
        "avg_resp_chars": (sum(resp_chars) / len(resp_chars)) if resp_chars else 0,
        "median_resp_chars": float(np.median(resp_chars)) if resp_chars else 0,
        "avg_resp_tokens": (sum(resp_tokens) / len(resp_tokens)) if resp_tokens else 0,
        "median_resp_tokens": float(np.median(resp_tokens)) if resp_tokens else 0,
        "max_resp_tokens": max(resp_tokens) if resp_tokens else 0,
        "min_resp_tokens": min(resp_tokens) if resp_tokens else 0,
    }

    out_path = write_results_json(
        Paths.lgt_results_dir(label, cfg.prompt_variant),
        f"lgt_eval_results_n{n}.json",
        {
            "config": {
                "eval_size": n, "max_new_tokens": cfg.max_new_tokens,
                "do_sample": cfg.do_sample, "adapter_dir": adapter_dir,
                "seed": cfg.seed,
            },
            "summary": summary,
            "rows": rows,
        },
    )
    print(f"LGT results saved -> {out_path}")
    print(f"  accuracy={summary['accuracy']:.1%}  "
          f"bbox_rate={summary['bbox_rate']:.1%}  "
          f"avg_tokens={summary['avg_resp_tokens']:.1f}")
    return summary
