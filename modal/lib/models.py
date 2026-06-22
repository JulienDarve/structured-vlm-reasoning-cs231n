"""Qwen2.5-VL-7B loader, LoRA wrapper, adapter save/load, and inference helper.

Mirrors the model setup in CS_231N_Qwen_SFT_2.ipynb so adapters produced here
are drop-in compatible with the existing held-out result tables.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import TrainConfig

QWEN_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"


def load_qwen(min_pixels: int, max_pixels: int):
    """Return (model, processor) for Qwen2.5-VL-7B-Instruct in bf16."""
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(
        QWEN_MODEL_ID,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    return model, processor


def apply_lora(model, cfg: "TrainConfig"):
    """Wrap `model` with a LoRA adapter; vision tower stays frozen."""
    from peft import LoraConfig, TaskType, get_peft_model

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=list(cfg.lora_target_modules),
        exclude_modules="visual\\..*",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    return model


def load_adapter(adapter_dir: str | None, min_pixels: int, max_pixels: int):
    """Load base Qwen, optionally wrapping it with a LoRA adapter.

    Pass `adapter_dir=None` (or "") to evaluate the base model with no adapter.
    """
    base, processor = load_qwen(min_pixels=min_pixels, max_pixels=max_pixels)
    if not adapter_dir:
        base.eval()
        return base, processor
    from peft import PeftModel

    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, processor


def save_adapter(model, processor, adapter_dir: str) -> None:
    import os

    os.makedirs(adapter_dir, exist_ok=True)
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)


def qwen_generate(
    model,
    processor,
    image,
    prompt: str,
    max_new_tokens: int = 512,
    do_sample: bool = False,
) -> str:
    """Inference wrapper. Decodes WITHOUT skipping special tokens so Qwen bbox
    tokens (<|object_ref_start|>, <|box_start|>, ...) stay visible for parsing.
    """
    import torch
    from qwen_vl_utils import process_vision_info

    model.eval()
    device = next(model.parameters()).device

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ],
    }]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=(
                processor.tokenizer.pad_token_id
                or processor.tokenizer.eos_token_id
            ),
        )
    new_tokens = out_ids[:, inputs["input_ids"].shape[1]:]
    response = processor.batch_decode(new_tokens, skip_special_tokens=False)[0].strip()
    response = response.replace("<|im_end|>", "").strip()

    del inputs, out_ids, image_inputs, video_inputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return response


def qwen_generate_batch(
    model,
    processor,
    images: list,
    prompts: list[str],
    max_new_tokens: int = 512,
    do_sample: bool = False,
) -> list[str]:
    """Batched inference wrapper. Left-pads so all sequences generate correctly.

    Each entry in `images` / `prompts` is one (image, prompt) pair. Returns
    responses in the same order, decoded WITHOUT skipping special tokens so
    Qwen bbox tokens stay visible for downstream parsing.
    Falls back to per-sample processing on CUDA OOM.
    """
    import torch
    from qwen_vl_utils import process_vision_info

    model.eval()
    device = next(model.parameters()).device

    messages_list = [
        [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": pmt},
        ]}]
        for img, pmt in zip(images, prompts)
    ]

    texts = [
        processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in messages_list
    ]

    all_image_inputs = []
    for msgs in messages_list:
        img_inputs, _ = process_vision_info(msgs)
        all_image_inputs.extend(img_inputs)

    # Left-pad so generation continues from the last real token in each sequence.
    orig_padding_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "left"
    try:
        inputs = processor(
            text=texts,
            images=all_image_inputs,
            return_tensors="pt",
            padding=True,
        ).to(device)
    finally:
        processor.tokenizer.padding_side = orig_padding_side

    try:
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                pad_token_id=(
                    processor.tokenizer.pad_token_id
                    or processor.tokenizer.eos_token_id
                ),
            )

        input_len = inputs["input_ids"].shape[1]
        new_ids = out_ids[:, input_len:]
        responses = processor.batch_decode(new_ids, skip_special_tokens=False)
        responses = [r.replace("<|im_end|>", "").strip() for r in responses]

        del inputs, out_ids, all_image_inputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return responses

    except torch.cuda.OutOfMemoryError:
        print(f"  [OOM] Batch of {len(images)} OOMed; falling back to per-sample.")
        del inputs, all_image_inputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return [
            qwen_generate(model, processor, img, pmt, max_new_tokens, do_sample)
            for img, pmt in zip(images, prompts)
        ]
