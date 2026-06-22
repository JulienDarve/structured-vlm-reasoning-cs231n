# CS231N Project - Improving Vision-Language Reasoning via Structured Perceptual Supervision


## Project Proposal

We investigate how to integrate structured spatial grounding directly into Chain-of-Thought (CoT) reasoning traces for Vision Language Models (VLMs). Modern Large Language Models (LLMs) have demonstrated powerful problem solving ability, and CoT has become a commonplace technique to enhance model capabilities. Reasoning about images is an important task for multimodal LLMs, yet there is no clear best solution to interface between continuous pixel inputs and discrete text tokens. Current long-reasoning approaches leave a critical gap: LongPerceptualThoughts (LPT) and LongGroundedThoughts (LGT) generate reasoning chains using text-only language models that never access the image, producing fluent but spatially unanchored thinking prone to hallucination. We plan to insert visual information into reasoning traces through structured bounding box prediction. We plan to use the images and existing CoT reasoning traces from LGT and incorporate bounding box prediction into the reasoning traces. We will train Qwen2.5-7B using SFT, DPO, and GRPO (time-permitting) on our augmented dataset. We will compare our method with LGT and LPT as well as other baselines in the field on visual reasoning benchmarks such as V* Bench, CV Bench, MMVP, RealWorldQA, and MMStar-V. We will also explore out of distribution language modelling benchmarks such as MMLU-pro to measure overall model performance. We will also analyze the levels of hallucinations and bounding box accuracies (IoU) in our resulting model, to see if our method grounds the model with the image effectively.

## Repo Overview

### Modal Overview

There are currently three modal volumnes:

`cs231n-data` which stores the training data

`cs231n-adapters` which stores the trained models (LoRA adapters) and outputs

`cs231n-hf-cache` the huggingface cache for downloaded model weights and huggingface dataset

### `cs231n_modal/modal/results/`
This folder stores documentation and results for the project

`cs231n_modal\modal\results\collaborator_comparison.md` comparison of training code between `cs231n_modal\modal\` and `grounded-vqa-sft` 

### Modal training infrastructure

```
modal/
|-- lib/
|   |-- app.py                      # Shared Modal app, image, Volume bindings, and Hugging Face secret.
|   |-- bbox.py                     # Shared bbox citation parsing and degenerate-loop detection utilities.
|   |-- config.py                   # TrainConfig, EvalConfig, and Paths definitions for Modal Volume layout.
|   |-- data.py                     # Training pickle loading, bbox metadata loading, label masking, and bbox coordinate rescaling.
|   `-- models.py                   # Qwen2.5-VL model loading, LoRA adapter handling, and generation helpers.
|-- train.py                        # Main Modal SFT training entrypoint used by experiment shims.
|-- evals/
|   |-- _common.py                  # Shared eval cache, MCQ parsing, generation, and scoring loop.
|   |-- prompts.py                  # Central registry for bbox and no-bbox evaluation prompt variants.
|   |-- vstar.py                    # V* Bench Modal eval.
|   |-- lgt.py                      # Held-out LGT Modal eval.
|   |-- cv_bench.py                 # CV-Bench Modal eval.
|   |-- mmvp.py                     # MMVP Modal eval.
|   |-- realworldqa.py              # RealWorldQA Modal eval.
|   |-- mmstar.py                   # MMStar-V Modal eval.
|   |-- inspect_dataset.py          # Debug entrypoint for inspecting cached eval dataset rows and schemas.
|   `-- run_all.py                  # Meta entrypoint for scheduling multiple evals against one adapter.
|-- experiments/
|   |-- sft2_bbox.py                # Bbox-augmented SFT_2 training and follow-up V*/LGT eval shim.
|   |-- sft2_no_bbox.py             # Matched no-bbox SFT_2 ablation and follow-up V*/LGT eval shim.
|   `-- lgt_data_exps.py            # LGT data inspection and analysis helpers for Modal experiments.
|-- rescale_pickle.py               # Modal utility for rewriting bbox citation coordinates to Qwen resized-frame coordinates.
|-- upload_data.py                  # One-shot uploader for streaming local training bundles into the cs231n-data Volume.
|-- rescore.py                      # Offline rescoring utility for saved LGT and V* result JSONs.
|-- diff_vstar.py                   # Per-row V* comparison utility for two adapter suffixes.
`-- results/
    |-- base_benchmark_results.md   # Benchmark summary table for the base Qwen Modal eval run.
    |-- cs231n_experiment_proposals.md # Proposed Modal-native experiment plan for grounded VQA SFT.
    |-- implementation_decisions.md # Notes on key implementation choices in the Modal infrastructure.
    `-- next_experiment_ideas.md    # Roadmap of follow-up experiments and analysis directions.
```