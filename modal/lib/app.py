"""Shared Modal app, image, and volume bindings.

Every Modal entrypoint in this repo imports `app`, `image`, `VOLUMES`, and
`hf_secret` from here. Keeping the bindings in one place means GPU defaults,
package pins, and volume names stay in sync across train/eval/upload code.
"""
from __future__ import annotations

import pathlib

import modal

APP_NAME = "vlm-bounding-boxes"

app = modal.App(APP_NAME)

volume = modal.Volume.from_name("cs231n-data", create_if_missing=True)
adapters_volume = modal.Volume.from_name("cs231n-adapters", create_if_missing=True)
hf_cache_volume = modal.Volume.from_name("cs231n-hf-cache", create_if_missing=True)

HF_CACHE_DIR = "/root/.cache/huggingface"

VOLUMES = {
    "/data": volume,
    "/adapters": adapters_volume,
    HF_CACHE_DIR: hf_cache_volume,
}

PINS = [
    "torch==2.5.1",
    "torchvision==0.20.1",
    "transformers==4.49.0",
    "peft>=0.12.0",
    "accelerate>=0.34.0",
    "datasets>=2.20.0",
    "qwen-vl-utils",
    "pillow",
    "huggingface_hub",
    "tqdm",
    "matplotlib",
    "numpy",
    "safetensors",
    "timm",
    "einops",
]

_MODAL_DIR = pathlib.Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*PINS)
    .env({"HF_HOME": HF_CACHE_DIR})
    .add_local_python_source("lib")
    .add_local_python_source("evals")
)

hf_secret = modal.Secret.from_name("huggingface")
