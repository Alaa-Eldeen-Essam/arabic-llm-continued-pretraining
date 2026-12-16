#!/usr/bin/env python3
"""Continue-pretrain Qwen2.5-3B-Instruct with Unsloth LoRA.

This phase assumes the base model and dataset already exist locally. It does
not download by design when --offline is used.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm_pipeline.io_utils import now_utc, require_file, write_json
from llm_pipeline.paths import apply_cache_environment, configured_file, load_training, project_path


def configure_training_warnings() -> None:
    """Suppress warnings that are either handled or caused by known dependencies.

    Needed to keep training logs readable while preserving real exceptions.
    Used before importing Unsloth, Transformers, or TRL.

    Inputs: none.
    Outputs: none; mutates warning filters, logging levels, and process env.
    """
    os.environ.pop("TRANSFORMERS_CACHE", None)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    warnings.filterwarnings(
        "ignore",
        message=r"Using `TRANSFORMERS_CACHE` is deprecated.*",
        category=FutureWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r".*torch\._dynamo\.config\.inline_inbuilt_nn_modules is deprecated.*",
        category=FutureWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r".*Calling register_constant\(\) on Enum subclasses is deprecated.*",
        category=FutureWarning,
    )
    logging.getLogger("torch.utils._pytree").setLevel(logging.ERROR)


def latest_checkpoint(output_dir: Path) -> Path | None:
    """Return the latest Hugging Face Trainer checkpoint in an output folder.

    Needed so training can resume automatically after interruption. Used by the
    training phase before calling `trainer.train`.

    Inputs: training output directory.
    Outputs: latest checkpoint path or None when no checkpoint exists.
    """
    if not output_dir.exists():
        return None
    checkpoints = []
    for path in output_dir.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        try:
            step = int(path.name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        checkpoints.append((step, path))
    if not checkpoints:
        return None
    return max(checkpoints, key=lambda item: item[0])[1]


def report_is_complete(report_path: Path) -> bool:
    """Return whether the training report marks a completed run.

    Needed to skip fully completed training by default while still allowing
    explicit retraining with `--restart`. Used at training startup.

    Inputs: training report path.
    Outputs: boolean completion flag.
    """
    if not report_path.exists():
        return False
    try:
        with report_path.open("r", encoding="utf-8") as handle:
            return json.load(handle).get("status") == "trained"
    except Exception:  # noqa: BLE001 - malformed report should not block resume.
        return False


def ensure_fast_qwen_tokenizer(model_dir: Path) -> bool:
    """Prefer Qwen2TokenizerFast when a local tokenizer.json exists.

    Needed because current Transformers can crash on the local slow Qwen2
    tokenizer path with `AttributeError: 'dict' object has no attribute
    'model_type'`. Used before Unsloth loads the local base model.

    Inputs: local model directory.
    Outputs: True when tokenizer_config.json was changed, otherwise False.
    """
    tokenizer_config = model_dir / "tokenizer_config.json"
    tokenizer_json = model_dir / "tokenizer.json"
    if not tokenizer_config.exists() or not tokenizer_json.exists():
        return False
    with tokenizer_config.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("tokenizer_class") == "Qwen2TokenizerFast":
        return False
    if payload.get("tokenizer_class") != "Qwen2Tokenizer":
        return False

    backup = model_dir / "tokenizer_config.json.bak"
    if not backup.exists():
        shutil.copy2(tokenizer_config, backup)
    payload["tokenizer_class"] = "Qwen2TokenizerFast"
    with tokenizer_config.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return True


def remove_legacy_transformers_version(model_dir: Path) -> bool:
    """Remove stale Transformers metadata that triggers tokenizer loading bugs.

    Needed because Transformers 4.57.2 loads local `config.json` as a dict and
    then accesses `_config.model_type` when the model config advertises
    `transformers_version <= 4.57.2`. Used before loading the local base model.

    Inputs: local model directory.
    Outputs: True when `config.json` was changed, otherwise False.
    """
    config_path = model_dir / "config.json"
    if not config_path.exists():
        return False
    with config_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if "transformers_version" not in payload:
        return False

    backup = model_dir / "config.json.bak"
    if not backup.exists():
        shutil.copy2(config_path, backup)
    payload.pop("transformers_version", None)
    with config_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return True


def tokenize_dataset_in_process(dataset_split, tokenizer, max_seq_length: int):
    """Tokenize a Hugging Face dataset split without multiprocessing.

    Needed because WSL mounted drives can reject the multiprocessing manager
    socket used by `datasets.map(num_proc=...)`, causing `Errno 95`. Used before
    creating `SFTTrainer` so Unsloth sees an already-tokenized dataset.

    Inputs: dataset split with a `text` column, tokenizer, and max sequence
    length.
    Outputs: Hugging Face `Dataset` containing `input_ids` and
    `attention_mask`.
    """
    from datasets import Dataset

    records = []
    total = len(dataset_split)
    for index, example in enumerate(dataset_split, start=1):
        encoded = tokenizer(
            example["text"],
            truncation=True,
            max_length=max_seq_length,
            return_token_type_ids=False,
            add_special_tokens=True,
        )
        records.append(
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
        )
        if index == 1 or index % 100 == 0 or index == total:
            print(f"Tokenized {index}/{total} examples", flush=True)
    return Dataset.from_list(records)


def main() -> int:
    """Run the Unsloth continued-pretraining CLI phase.

    Needed as phase 06 to train a LoRA adapter from local dataset and model
    files. Used after model download and dataset creation.

    Inputs: command-line arguments, local base model, and train/validation
    JSONL files.
    Outputs: exit code, saved adapter/tokenizer files, and training report.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Force Hugging Face/Transformers offline mode.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional short-run override for validation.")
    parser.add_argument("--restart", action="store_true", help="Delete existing training output and start from the base model.")
    args = parser.parse_args()

    apply_cache_environment()
    configure_training_warnings()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    cfg = load_training()
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    train_path = require_file(configured_file("train_dataset"), "train dataset")
    validation_path = require_file(configured_file("validation_dataset"), "validation dataset")
    base_dir = project_path(model_cfg["local_base_dir"])
    adapter_dir = project_path(model_cfg["adapter_dir"])
    report_path = configured_file("train_report")
    if not base_dir.exists():
        raise FileNotFoundError(f"Base model is missing. Run 05_download_model.py later: {base_dir}")
    if remove_legacy_transformers_version(base_dir):
        print(f"Removed stale transformers_version from local config.json: {base_dir}")
    if ensure_fast_qwen_tokenizer(base_dir):
        print(f"Updated local tokenizer_config.json to use Qwen2TokenizerFast: {base_dir}")
    if args.restart:
        if adapter_dir.exists():
            shutil.rmtree(adapter_dir)
        report_path.unlink(missing_ok=True)
    elif report_is_complete(report_path) and (adapter_dir / "adapter_config.json").exists():
        print(f"Training already completed, skipping. Use --restart to train again: {adapter_dir}")
        return 0
    resume_checkpoint = latest_checkpoint(adapter_dir)
    if resume_checkpoint is not None:
        print(f"Resuming training from checkpoint: {resume_checkpoint}")

    from unsloth import FastLanguageModel
    from datasets import load_dataset
    import torch
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(base_dir),
        max_seq_length=int(train_cfg["max_seq_length"]),
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=int(train_cfg["lora_rank"]),
        target_modules=list(train_cfg["target_modules"]),
        lora_alpha=int(train_cfg["lora_alpha"]),
        lora_dropout=float(train_cfg["lora_dropout"]),
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    data_files = {"train": str(train_path)}
    if validation_path.stat().st_size > 0:
        data_files["validation"] = str(validation_path)
    dataset = load_dataset("json", data_files=data_files)
    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    use_fp16 = bool(torch.cuda.is_available() and not use_bf16)
    print(f"Training precision: bf16={use_bf16}, fp16={use_fp16}")
    dataset_num_proc = int(train_cfg.get("dataset_num_proc", 1))
    max_seq_length = int(train_cfg["max_seq_length"])
    packing = bool(train_cfg.get("packing", False))
    print("Dataset tokenization mode: in-process")
    print(f"Packing enabled: {packing}")
    train_dataset = tokenize_dataset_in_process(dataset["train"], tokenizer, max_seq_length)
    eval_dataset = None
    if "validation" in dataset:
        eval_dataset = tokenize_dataset_in_process(dataset["validation"], tokenizer, max_seq_length)

    training_args = SFTConfig(
        output_dir=str(adapter_dir),
        per_device_train_batch_size=int(train_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(train_cfg["gradient_accumulation_steps"]),
        num_train_epochs=float(train_cfg["num_train_epochs"]),
        learning_rate=float(train_cfg["learning_rate"]),
        warmup_ratio=float(train_cfg["warmup_ratio"]),
        lr_scheduler_type=str(train_cfg["lr_scheduler_type"]),
        logging_steps=int(train_cfg["logging_steps"]),
        save_steps=int(train_cfg["save_steps"]),
        fp16=use_fp16,
        bf16=use_bf16,
        optim="adamw_8bit",
        report_to=[],
        max_steps=args.max_steps if args.max_steps is not None else -1,
        dataset_text_field="input_ids",
        dataset_num_proc=dataset_num_proc,
        max_length=max_seq_length,
        packing=packing,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
    )
    if resume_checkpoint is not None:
        metrics = trainer.train(resume_from_checkpoint=str(resume_checkpoint))
    else:
        metrics = trainer.train()
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    write_json(
        report_path,
        {
            "timestamp_utc": now_utc(),
            "status": "trained",
            "base_dir": str(base_dir),
            "adapter_dir": str(adapter_dir),
            "metrics": metrics.metrics,
            "offline": args.offline,
            "bf16": use_bf16,
            "fp16": use_fp16,
            "dataset_num_proc": dataset_num_proc,
            "tokenization_mode": "in-process",
            "packing": packing,
        },
    )
    print(f"Saved LoRA adapter to: {adapter_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
