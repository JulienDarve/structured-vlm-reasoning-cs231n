"""Shared training entrypoint. Both SFT_2 (bbox) and SFT_2_no_bbox call this.

Run directly:
    modal run modal/lib/train.py --target-field assistant_aug --output-suffix r16

Typically called by experiment shims in modal/experiments/.
"""
from __future__ import annotations

import json
import math
import random
import time

import modal

from lib.app import VOLUMES, adapters_volume, app, hf_secret, image, volume
from lib.config import Paths, TrainConfig


@app.function(
    image=image,
    gpu="L40S",
    timeout=4 * 60 * 60,
    volumes=VOLUMES,
    secrets=[hf_secret],
)
def train_run(cfg: TrainConfig) -> str:
    """Run one full SFT pass and save the adapter + loss curve to /adapters."""
    import os

    import numpy as np
    import torch
    from PIL import Image
    from torch.optim import AdamW
    from tqdm.auto import tqdm
    from transformers import get_cosine_schedule_with_warmup

    from lib.bbox import count_bbox_citations_in_text
    from lib.data import (
        build_training_inputs,
        iter_training_examples,
        load_training_pickle,
        resolve_image_path,
    )
    from lib.models import apply_lora, load_qwen, save_adapter

    random.seed(cfg.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1e9 if device == "cuda" else 0
    print(f"Device: {device}  |  GPU: {gpu_name}  |  Total VRAM: {total_vram:.1f} GB")

    print(f"\nLoading training pickle: {cfg.train_pickle}")
    rows = load_training_pickle(cfg.train_pickle)
    if cfg.n_examples and cfg.n_examples < len(rows):
        rows = rows[: cfg.n_examples]
    print(f"  {len(rows)} training examples loaded.")
    sample_aug = rows[0].get(cfg.target_field, "")
    counted = count_bbox_citations_in_text(sample_aug)
    n_cit = rows[0].get("n_citations")
    print(f"  Smoke test: target_field={cfg.target_field}  bbox_count={counted}  "
          f"(pickle n_citations={n_cit})")

    print("\nLoading Qwen2.5-VL-7B-Instruct...")
    model, processor = load_qwen(
        min_pixels=cfg.qwen_min_pixels,
        max_pixels=cfg.qwen_max_pixels,
    )
    print(f"  VRAM after base: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    model = apply_lora(model, cfg)
    vision_trainable = [
        n for n, p in model.named_parameters() if p.requires_grad and "visual" in n
    ]
    assert not vision_trainable, f"Vision tower has trainable params: {vision_trainable[:3]}"

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(
        trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay,
        betas=(0.9, 0.999), eps=1e-8,
    )

    n_micro = len(rows) * cfg.epochs
    n_optim = math.ceil(n_micro / cfg.grad_accum)
    n_warmup = int(cfg.warmup_ratio * n_optim)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=n_warmup, num_training_steps=n_optim,
    )
    print(f"\nSchedule: micro={n_micro}  optim={n_optim}  warmup={n_warmup}  "
          f"effective_batch={cfg.micro_batch*cfg.grad_accum}")

    losses_per_microstep: list[float] = []
    losses_per_optimstep: list[tuple[int, float]] = []
    running_loss = 0.0
    n_skipped = 0

    model.train()
    optimizer.zero_grad()
    t0 = time.time()
    micro_step = -1

    for epoch in range(cfg.epochs):
        pbar = tqdm(
            iter_training_examples(rows, cfg, epoch, Paths.DOCCI_IMAGE_DIR),
            total=len(rows),
            desc=f"Epoch {epoch+1}/{cfg.epochs}",
        )
        for micro_step, (_idx, ex) in enumerate(pbar):
            try:
                img_path = resolve_image_path(ex, Paths.DOCCI_IMAGE_DIR)
                pil_img = Image.open(img_path).convert("RGB")
                asst_text = ex[cfg.target_field]
                inputs = build_training_inputs(
                    processor, pil_img, ex["user_text"], asst_text,
                    cfg.max_seq_len, device,
                )
            except Exception as e:  # noqa: BLE001
                n_skipped += 1
                if n_skipped <= 5:
                    print(f"  Skip: {e}")
                continue

            outputs = model(**inputs)
            loss = outputs.loss / cfg.grad_accum
            loss.backward()

            loss_val = float(outputs.loss.detach().cpu())
            losses_per_microstep.append(loss_val)
            running_loss += loss_val

            del inputs, outputs, loss
            if (micro_step + 1) % 50 == 0:
                torch.cuda.empty_cache()

            if (micro_step + 1) % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=cfg.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                optim_step = (micro_step + 1) // cfg.grad_accum
                avg = running_loss / cfg.grad_accum
                running_loss = 0.0
                losses_per_optimstep.append((optim_step, avg))
                pbar.set_postfix({
                    "step": optim_step,
                    "loss": f"{avg:.3f}",
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                    "vram": f"{torch.cuda.memory_allocated()/1e9:.1f}GB",
                })

    if micro_step >= 0 and (micro_step + 1) % cfg.grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad()

    train_time_min = (time.time() - t0) / 60
    final_loss = losses_per_optimstep[-1][1] if losses_per_optimstep else float("nan")
    print(f"\nTraining complete: {train_time_min:.1f} min  "
          f"final_smoothed_loss={final_loss:.4f}  "
          f"peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f} GB  "
          f"skipped={n_skipped}")

    # ── Save adapter + loss curve to /adapters ──────────────────────────────
    adapter_dir = Paths.adapter(cfg.output_suffix)
    print(f"\nSaving adapter -> {adapter_dir}")
    save_adapter(model, processor, adapter_dir)

    loss_json = Paths.loss_curve_json(cfg.output_suffix)
    with open(loss_json, "w") as f:
        json.dump({
            "micro_step_losses": losses_per_microstep,
            "optim_step_losses": losses_per_optimstep,
            "train_time_min": train_time_min,
            "config": cfg.__dict__,
        }, f, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 5))
        xs = np.arange(1, len(losses_per_microstep) + 1)
        ax.plot(xs, losses_per_microstep, alpha=0.25, linewidth=0.7,
                color="steelblue", label="per-microstep")
        window = max(20, len(losses_per_microstep) // 100)
        if len(losses_per_microstep) >= window:
            smoothed = np.convolve(
                losses_per_microstep, np.ones(window) / window, mode="valid"
            )
            ax.plot(np.arange(window, len(losses_per_microstep) + 1), smoothed,
                    color="darkblue", linewidth=2, label=f"rolling (w={window})")
        ax.set_xlabel("micro-step"); ax.set_ylabel("loss")
        ax.set_title(f"Loss curve — {cfg.output_suffix}  "
                     f"(r={cfg.lora_r}, lr={cfg.lr})")
        ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(Paths.loss_curve_png(cfg.output_suffix), dpi=150)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        print(f"  (loss plot skipped: {e})")

    adapters_volume.commit()
    print(f"Adapter committed to volume. Path: {adapter_dir}")
    return adapter_dir


@app.local_entrypoint()
def train(
    target_field: str = "assistant_aug",
    output_suffix: str = "r16",
    n_examples: int = 5000,
    gpu: str = "L40S",  # any Modal GPU string: L40S, A100-40GB, A100-80GB, H100, L4, T4
):
    cfg = TrainConfig(
        target_field=target_field,  # type: ignore[arg-type]
        output_suffix=output_suffix,
        n_examples=n_examples,
    )
    adapter = train_run.with_options(gpu=gpu).remote(cfg)
    print(f"\nFinal adapter path on /adapters: {adapter}")
