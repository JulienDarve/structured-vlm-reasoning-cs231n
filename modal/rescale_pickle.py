"""One-shot rescaler: rewrite bbox citations in the training pickle from
original-image pixel coords to Qwen's resized frame.

Qwen2.5-VL expects bbox coords in <|box_start|>...<|box_end|> to be in the
*resized* image frame (post smart_resize at min/max_pixels). Florence-2's
DOCCI annotations are in original-image pixels, so the SFT pickle built in
colab/training/CS_231N_Qwen_SFT_1.ipynb has the wrong frame for any image
larger than ~max_pixels (which is most of DOCCI).

Run:
    modal run modal/rescale_pickle.py
    modal run modal/rescale_pickle.py --dry-run
    modal run modal/rescale_pickle.py --src /data/exp6/augmented_train_5000_qwen.pkl

Output filename embeds max_pixels so re-runs with different caps produce
sibling files instead of overwriting.
"""
from __future__ import annotations

import modal

from lib.app import VOLUMES, app, image, volume
from lib.config import Paths, TrainConfig


@app.function(image=image, volumes=VOLUMES, timeout=60 * 60)
def rescale_run(
    src_pickle: str,
    min_pixels: int,
    max_pixels: int,
    dry_run: bool = False,
) -> str:
    import os
    import pickle
    import statistics

    from PIL import Image
    from qwen_vl_utils import smart_resize

    from lib.data import (
        load_training_pickle,
        rescale_bbox_citations,
        resolve_image_path,
    )

    if "_resized_" in os.path.basename(src_pickle):
        raise RuntimeError(
            f"Refusing to rescale an already-rescaled pickle: {src_pickle}. "
            "Point --src at the original-coord pickle instead."
        )

    print(f"Loading source pickle: {src_pickle}")
    rows = load_training_pickle(src_pickle)
    print(f"  {len(rows)} rows")
    print(f"  min_pixels={min_pixels}  max_pixels={max_pixels}")

    image_root = Paths.DOCCI_IMAGE_DIR
    scale_factors: list[float] = []
    rewrite_count = 0
    rows_rewritten = 0
    total_subs = 0
    skipped_missing_image = 0
    dim_mismatches = 0
    preview_shown = 0

    for i, row in enumerate(rows):
        try:
            img_path = resolve_image_path(row, image_root)
            with Image.open(img_path) as im:
                orig_w, orig_h = im.size
        except Exception as e:  # noqa: BLE001
            skipped_missing_image += 1
            if skipped_missing_image <= 3:
                print(f"  [skip image] row={i} err={e}")
            continue

        rh, rw = smart_resize(
            orig_h, orig_w, factor=28, min_pixels=min_pixels, max_pixels=max_pixels
        )
        row["orig_width"] = orig_w
        row["orig_height"] = orig_h
        row["resized_width"] = int(rw)
        row["resized_height"] = int(rh)
        scale_factors.append(rw / orig_w)

        row_had_aug_sub = False
        for field in ("assistant_aug", "assistant_orig"):
            text = row.get(field)
            if not isinstance(text, str) or not text:
                continue
            rewritten, n = rescale_bbox_citations(
                text, orig_w, orig_h, min_pixels, max_pixels
            )
            if n > 0:
                row[field] = rewritten
                if field == "assistant_aug":
                    row_had_aug_sub = True
                    total_subs += n
        if row_had_aug_sub:
            rows_rewritten += 1

        if preview_shown < 4 and row.get("assistant_aug"):
            snippet = row["assistant_aug"]
            i0 = snippet.find("<|box_start|>")
            if i0 != -1:
                print(
                    f"  [preview row={i}] {orig_w}x{orig_h} -> {int(rw)}x{int(rh)}  "
                    f"scale={rw/orig_w:.3f}\n    {snippet[i0:i0+120]!r}"
                )
                preview_shown += 1

        rewrite_count += 1
        if rewrite_count % 500 == 0:
            print(f"  processed {rewrite_count} rows")

    print("")
    print(f"Rows processed:        {rewrite_count}")
    print(f"Rows w/ rescaled aug:  {rows_rewritten}")
    print(f"Total box subs (aug):  {total_subs}")
    print(f"Images missing:        {skipped_missing_image}")
    if scale_factors:
        print(
            f"Scale factor (x-axis): "
            f"mean={statistics.mean(scale_factors):.3f} "
            f"median={statistics.median(scale_factors):.3f} "
            f"min={min(scale_factors):.3f} max={max(scale_factors):.3f}"
        )

    if dry_run:
        print("\n[dry-run] not writing output")
        return ""

    base, ext = os.path.splitext(src_pickle)
    dst = f"{base}_resized_{max_pixels}{ext}"
    print(f"\nWriting: {dst}")
    with open(dst, "wb") as f:
        pickle.dump(rows, f)
    volume.commit()
    print("Done.")
    return dst


@app.local_entrypoint()
def main(
    src: str = Paths.TRAIN_PICKLE_ORIG_COORDS,
    dry_run: bool = False,
):
    cfg = TrainConfig()
    out = rescale_run.remote(
        src_pickle=src,
        min_pixels=cfg.qwen_min_pixels,
        max_pixels=cfg.qwen_max_pixels,
        dry_run=dry_run,
    )
    if out:
        print(f"\nNew pickle: {out}")
        print("Update Paths.TRAIN_PICKLE in modal/lib/config.py to point at it.")
