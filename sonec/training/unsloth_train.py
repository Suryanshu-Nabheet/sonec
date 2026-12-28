#!/usr/bin/env python3
"""Unsloth QLoRA SFT for sonec on Linux CUDA.

Usage (via sonec train --backend unsloth, or directly):
  python -m sonec.training.unsloth_train \\
    --model Qwen/Qwen3.5-2B \\
    --data artifacts/train/checkpoints/sonec-sft-unsloth/train_messages.jsonl \\
    --out artifacts/train/checkpoints/sonec-sft-unsloth \\
    --steps 300
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

from sonec.training.lora import select_lora_target_modules


def _load_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"empty dataset: {path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="sonec Unsloth QLoRA trainer")
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--valid-data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    args = parser.parse_args()

    try:
        from unsloth import FastLanguageModel
    except ImportError as exc:
        raise SystemExit(
            "Unsloth not installed. On Linux CUDA: pip install 'sonec[train-cuda]'"
        ) from exc

    try:
        import torch
        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise SystemExit(
            "Missing train deps (torch/datasets/trl). pip install 'sonec[train-cuda]'"
        ) from exc

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for Unsloth training")

    args.out.mkdir(parents=True, exist_ok=True)
    rows = _load_rows(args.data)
    valid_rows = _load_rows(args.valid_data) if args.valid_data else None

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )
    target_modules = select_lora_target_modules(name for name, _ in model.named_modules())
    print(f"lora_target_modules={target_modules}")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=target_modules,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    dataset = Dataset.from_list(rows)
    eval_dataset = Dataset.from_list(valid_rows) if valid_rows else None

    def formatting_func(examples: dict) -> list[str]:
        texts: list[str] = []
        messages_col = examples["messages"]
        for messages in messages_col:
            texts.append(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        return texts

    eval_strategy_name = (
        "eval_strategy"
        if "eval_strategy" in inspect.signature(SFTConfig).parameters
        else "evaluation_strategy"
    )
    training_options = {
        "output_dir": str(args.out / "hf_trainer"),
        "max_steps": max(1, args.steps),
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "logging_steps": 10,
        "save_strategy": "no",
        "bf16": torch.cuda.is_bf16_supported(),
        "fp16": not torch.cuda.is_bf16_supported(),
        "optim": "adamw_8bit",
        "seed": 3407,
        "report_to": [],
        "max_seq_length": args.max_seq_length,
        "dataset_text_field": None,
        "packing": False,
        eval_strategy_name: "steps" if eval_dataset is not None else "no",
    }
    if eval_dataset is not None:
        training_options["eval_steps"] = max(1, min(50, args.steps // 5))

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        formatting_func=formatting_func,
        args=SFTConfig(**training_options),
    )
    trainer.train()
    validation_metrics = trainer.evaluate() if eval_dataset is not None else {}
    if validation_metrics:
        print(json.dumps({"validation": validation_metrics}))
    model.save_pretrained(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    (args.out / "SONEC_TRAIN.json").write_text(
        json.dumps(
            {
                "backend": "unsloth",
                "base_model": args.model,
                "steps": args.steps,
                "train_examples": len(rows),
                "validation_examples": len(valid_rows or []),
                "validation_metrics": validation_metrics,
                "target_modules": target_modules,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    # Ensure adapter_config.json exists for sonec weights readiness.
    cfg = args.out / "adapter_config.json"
    if not cfg.exists():
        # PEFT save_pretrained should write it; if only adapter_model exists, synthesize minimal.
        peft = args.out / "adapter_model.safetensors"
        if peft.exists():
            cfg.write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "base_model_name_or_path": args.model,
                        "product": "sonec",
                        "author": "Suryanshu Nabheet",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    print(f"saved_adapter={args.out}")


if __name__ == "__main__":
    main()
