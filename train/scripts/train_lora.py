#!/usr/bin/env python3
"""Train a high-rank LoRA adapter from train/datasets/train.jsonl using Unsloth.

Targets ALL linear layers (attention + MLP gate/up/down) for knowledge injection,
records provenance (Git wiki commit SHA) into train/manifest.json, and optionally
merges BF16 safetensors ready for deployment on an RTX PRO 5000 Blackwell (72GB).

Usage (on Linux GPU VM):
    python train/scripts/train_lora.py --config train/config/lora_14b.yaml --topics customs --merge-16bit
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path

import yaml


def git_short_sha(root: Path) -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True)
        return out.strip()
    except Exception:
        return "uncommitted"


def record_manifest(root: Path, entry: dict) -> None:
    manifest_path = root / "train" / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"schema_version": 1, "project": "Fursa", "runs": []}
    manifest.setdefault("runs", []).append(entry)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune local model weights from Fursa LLM Wiki dataset.")
    parser.add_argument("--config", type=Path, default=Path("train/config/lora_14b.yaml"))
    parser.add_argument("--topics", nargs="+", default=["customs"], help="Topics recorded in train/manifest.json")
    parser.add_argument("--run-id", default=None, help="Optional run identifier")
    parser.add_argument("--merge-16bit", action="store_true", help="Export merged BF16 safetensors after training")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    cfg = yaml.safe_load((args.root / args.config).read_text(encoding="utf-8"))
    tcfg = cfg["training"]
    lcfg = cfg["lora"]

    # Import heavy GPU libraries only after CLI/config validation
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["base_model"],
        max_seq_length=cfg["max_seq_length"],
        dtype=None,
        load_in_4bit=cfg.get("load_in_4bit", True),
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=lcfg["r"],
        target_modules=lcfg["target_modules"],
        lora_alpha=lcfg["lora_alpha"],
        lora_dropout=lcfg.get("lora_dropout", 0.0),
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=tcfg.get("seed", 42),
    )

    dataset_path = str(args.root / tcfg["dataset_path"])
    ds = load_dataset("json", data_files=dataset_path, split="train")

    def format_chat(batch):
        texts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            for msgs in batch["messages"]
        ]
        return {"text": texts}

    ds = ds.map(format_chat, batched=True)
    print(f"Loaded {len(ds)} training examples. Sample formatted text:\n{ds[0]['text'][:600]}\n---")

    run_id = args.run_id or f"bake-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir = args.root / tcfg["output_dir"] / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        dataset_text_field="text",
        max_seq_length=cfg["max_seq_length"],
        packing=tcfg.get("packing", False),
        args=SFTConfig(
            output_dir=str(out_dir),
            num_train_epochs=tcfg["num_train_epochs"],
            per_device_train_batch_size=tcfg["per_device_train_batch_size"],
            gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
            learning_rate=float(tcfg["learning_rate"]),
            lr_scheduler_type=tcfg.get("lr_scheduler_type", "cosine"),
            warmup_ratio=tcfg.get("warmup_ratio", 0.05),
            weight_decay=tcfg.get("weight_decay", 0.01),
            logging_steps=tcfg.get("logging_steps", 10),
            save_strategy=tcfg.get("save_strategy", "steps"),
            save_steps=tcfg.get("save_steps", 100),
            save_total_limit=tcfg.get("save_total_limit", 6),
            bf16=True,
            optim="adamw_8bit",
            seed=tcfg.get("seed", 42),
            report_to="none",
        ),
    )

    trainer.train()

    lora_dir = out_dir / "lora"
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    print(f"Saved LoRA adapter -> {lora_dir}")

    merged_dir = None
    if args.merge_16bit:
        merged_dir = out_dir / "merged-bf16"
        model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
        print(f"Saved merged BF16 model (ready for 72GB Blackwell) -> {merged_dir}")

    record_manifest(
        args.root,
        {
            "run_id": run_id,
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "wiki_commit": git_short_sha(args.root),
            "topics": args.topics,
            "base_model": cfg["base_model"],
            "lora_r": lcfg["r"],
            "train_rows": len(ds),
            "adapter_path": str(lora_dir.relative_to(args.root).as_posix()),
            "merged_path": str(merged_dir.relative_to(args.root).as_posix()) if merged_dir else None,
            "eval_scores": None,
        },
    )
    print(f"Recorded run '{run_id}' in train/manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
