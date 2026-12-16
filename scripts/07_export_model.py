#!/usr/bin/env python3
"""Export the trained adapter to merged and GGUF artifacts."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm_pipeline.io_utils import now_utc, write_json
from llm_pipeline.paths import apply_cache_environment, configured_file, load_training, project_path


def has_merged_model_artifacts(path: Path) -> bool:
    """Return whether a merged Hugging Face model directory looks usable.

    Needed because Unsloth can print a save message even when no model files
    are written. Used before skipping existing exports and after saving.

    Inputs: merged model directory.
    Outputs: True when config, tokenizer, and model weights are present.
    """
    if not path.exists() or not path.is_dir():
        return False
    has_config = (path / "config.json").exists()
    has_tokenizer = (path / "tokenizer.json").exists() or (path / "tokenizer.model").exists()
    has_weights = any(path.glob("*.safetensors")) or any(path.glob("*.bin"))
    return has_config and has_tokenizer and has_weights


def list_directory_files(path: Path) -> list[str]:
    """List direct file names in a directory for diagnostics.

    Needed for export reports when validation fails. Used after attempted
    merged-model saving.

    Inputs: directory path.
    Outputs: sorted file names, or an empty list when the directory is absent.
    """
    if not path.exists():
        return []
    return sorted(child.name for child in path.iterdir())


def ensure_adapter_base_path(adapter_dir: Path, base_dir: Path) -> None:
    """Ensure the LoRA adapter points to the configured local base model.

    Needed because export must stay offline and must not resolve the base model
    from Hugging Face. Used before loading the adapter with Unsloth.

    Inputs: adapter directory and configured local base model directory.
    Outputs: none; updates adapter_config.json only when the path is stale.
    """
    adapter_config = adapter_dir / "adapter_config.json"
    if not adapter_config.exists():
        return
    data = json.loads(adapter_config.read_text(encoding="utf-8"))
    expected = str(base_dir)
    if data.get("base_model_name_or_path") == expected:
        return
    backup = adapter_dir / "adapter_config.json.bak"
    if not backup.exists():
        shutil.copy2(adapter_config, backup)
    data["base_model_name_or_path"] = expected
    adapter_config.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def configure_export_environment() -> None:
    """Configure export-time environment and suppress handled warnings.

    Needed so export obeys the project-local cache contract and avoids known
    deprecation noise. Used before importing Unsloth.

    Inputs: none.
    Outputs: none; mutates process environment and warning filters.
    """
    os.environ.pop("TRANSFORMERS_CACHE", None)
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


def main() -> int:
    """Run the model-export CLI phase.

    Needed as phase 07 to convert the trained adapter into merged and optional
    GGUF artifacts. Used after training completes.

    Inputs: command-line arguments and local adapter directory.
    Outputs: exit code, merged model files, optional GGUF files, and export
    report.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Force Hugging Face/Transformers offline mode.")
    parser.add_argument("--gguf", action="store_true", help="Also create GGUF. This may require a working local llama.cpp toolchain.")
    parser.add_argument("--skip-gguf", action="store_true", help="Deprecated compatibility flag. GGUF is skipped by default.")
    parser.add_argument("--restart", action="store_true", help="Delete existing export outputs and export again.")
    parser.add_argument(
        "--max-memory-usage",
        type=float,
        default=0.5,
        help="Maximum memory fraction passed to Unsloth merged export.",
    )
    args = parser.parse_args()

    apply_cache_environment()
    configure_export_environment()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.offline and args.gguf:
        raise RuntimeError(
            "Refusing GGUF export in --offline mode because Unsloth may install apt/pip packages "
            "and clone/build llama.cpp. Run offline export without --gguf first, then use a separate "
            "local llama.cpp conversion step when the toolchain is already prepared."
        )

    cfg = load_training()["model"]
    base_dir = project_path(cfg["local_base_dir"])
    adapter_dir = project_path(cfg["adapter_dir"])
    merged_dir = project_path(cfg["merged_dir"])
    gguf_dir = project_path(cfg["gguf_dir"])
    report_path = configured_file("export_report")
    if not base_dir.exists():
        raise FileNotFoundError(f"Base model directory is missing: {base_dir}")
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory is missing: {adapter_dir}")
    gguf_exists = gguf_dir.exists() and any(gguf_dir.glob("*.gguf"))
    merged_exists = has_merged_model_artifacts(merged_dir)
    if merged_exists and (not args.gguf or gguf_exists) and not args.restart:
        if not report_path.exists():
            write_json(
                report_path,
                {
                    "timestamp_utc": now_utc(),
                    "status": "exported",
                    "adapter_dir": str(adapter_dir),
                    "merged_dir": str(merged_dir),
                    "gguf_dir": str(gguf_dir),
                    "gguf_requested": args.gguf,
                    "gguf_written": gguf_exists,
                    "resumed_existing_outputs": True,
                },
            )
        print(f"Export already exists, skipping. Use --restart to export again: {merged_dir}")
        return 0
    if args.restart:
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        if args.gguf and gguf_dir.exists():
            shutil.rmtree(gguf_dir)
        report_path.unlink(missing_ok=True)
    elif merged_dir.exists() and not any(merged_dir.iterdir()):
        shutil.rmtree(merged_dir)

    from unsloth import FastLanguageModel

    ensure_adapter_base_path(adapter_dir, base_dir)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_dir),
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_merged(
        str(merged_dir),
        tokenizer,
        save_method="merged_16bit",
        maximum_memory_usage=args.max_memory_usage,
    )
    if not has_merged_model_artifacts(merged_dir):
        files = list_directory_files(merged_dir)
        write_json(
            report_path,
            {
                "timestamp_utc": now_utc(),
                "status": "failed_empty_or_incomplete_merged_export",
                "base_dir": str(base_dir),
                "adapter_dir": str(adapter_dir),
                "merged_dir": str(merged_dir),
                "files_written": files,
                "message": "Merged export did not produce config, tokenizer, and weight files.",
            },
        )
        raise RuntimeError(
            "Merged export did not produce a usable Hugging Face model. "
            f"Files found in {merged_dir}: {files}. "
            "Check the Unsloth output above for merge/save warnings."
        )

    gguf_written = False
    if args.gguf:
        gguf_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method=str(cfg["gguf_quantization"]))
        gguf_written = True

    write_json(
        report_path,
        {
            "timestamp_utc": now_utc(),
            "status": "exported",
            "adapter_dir": str(adapter_dir),
            "merged_dir": str(merged_dir),
            "gguf_dir": str(gguf_dir),
            "gguf_requested": args.gguf,
            "gguf_written": gguf_written,
        },
    )
    print(f"Saved merged model to: {merged_dir}")
    if gguf_written:
        print(f"Saved GGUF model files to: {gguf_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
