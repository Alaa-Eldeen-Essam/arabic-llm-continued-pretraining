#!/usr/bin/env python3
"""Convert the merged Hugging Face model to GGUF using local llama.cpp only."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm_pipeline.io_utils import now_utc, write_json
from llm_pipeline.paths import configured_file, load_training, project_path


def find_quantizer(llama_cpp_dir: Path) -> Path | None:
    """Find a built llama.cpp quantizer binary.

    Needed because the converter can create f16/bf16 GGUF, while q4_k_m
    requires `llama-quantize`. Used before quantization.

    Inputs: local llama.cpp checkout directory.
    Outputs: quantizer path or None when not built.
    """
    names = ["llama-quantize", "quantize", "llama-quantize.exe", "quantize.exe"]
    roots = [
        llama_cpp_dir / "build" / "bin",
        llama_cpp_dir / "build" / "bin" / "Release",
        llama_cpp_dir / "build" / "tools" / "quantize",
        llama_cpp_dir / "build" / "tools" / "quantize" / "Release",
    ]
    for root in roots:
        for name in names:
            candidate = root / name
            if candidate.exists():
                return candidate
    return None


def run_command(command: list[str]) -> None:
    """Run a subprocess command and fail with context on non-zero exit.

    Needed so build, conversion, and quantization failures are explicit. Used
    by the local GGUF conversion phase.

    Inputs: command argument list.
    Outputs: none; raises RuntimeError on command failure.
    """
    print("Running:", " ".join(command), flush=True)
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {completed.returncode}: {' '.join(command)}")


def build_llama_cpp(llama_cpp_dir: Path, jobs: int) -> None:
    """Build local llama.cpp with CMake without network access.

    Needed when `llama-quantize` is not already built. Used only when the user
    passes `--build-llama-cpp`.

    Inputs: llama.cpp directory and parallel build job count.
    Outputs: built files under `llama.cpp/build`.
    """
    build_dir = llama_cpp_dir / "build"
    run_command(
        [
            "cmake",
            "-S",
            str(llama_cpp_dir),
            "-B",
            str(build_dir),
            "-DGGML_CUDA=OFF",
            "-DBUILD_SHARED_LIBS=OFF",
        ]
    )
    run_command(["cmake", "--build", str(build_dir), "--config", "Release", "-j", str(jobs)])


def main() -> int:
    """Run the local merged-HF to GGUF conversion phase.

    Needed between merged model export and Ollama Modelfile creation. Used
    after `07_export_model.py --offline`.

    Inputs: command-line arguments, merged model directory, local llama.cpp.
    Outputs: exit code, GGUF files, and GGUF report JSON.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restart", action="store_true", help="Delete existing GGUF output and convert again.")
    parser.add_argument("--build-llama-cpp", action="store_true", help="Build local llama.cpp with CMake if quantizer is missing.")
    parser.add_argument("--jobs", type=int, default=4, help="Parallel CMake build jobs when --build-llama-cpp is used.")
    parser.add_argument("--llama-cpp-dir", default="llama.cpp", help="Project-relative or absolute llama.cpp checkout path.")
    parser.add_argument("--outtype", default="f16", choices=["f16", "bf16", "f32"], help="Intermediate GGUF precision.")
    args = parser.parse_args()

    cfg = load_training()["model"]
    merged_dir = project_path(cfg["merged_dir"])
    gguf_dir = project_path(cfg["gguf_dir"])
    report_path = configured_file("gguf_report")
    llama_cpp_dir = Path(args.llama_cpp_dir)
    if not llama_cpp_dir.is_absolute():
        llama_cpp_dir = project_path(args.llama_cpp_dir)

    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    final_gguf = gguf_dir / cfg["gguf_filename"]
    intermediate_gguf = gguf_dir / f"qwen2_5_3b_domain_{args.outtype}.gguf"

    if final_gguf.exists() and report_path.exists() and not args.restart:
        print(f"GGUF already exists, skipping. Use --restart to rebuild: {final_gguf}")
        return 0
    if args.restart:
        final_gguf.unlink(missing_ok=True)
        intermediate_gguf.unlink(missing_ok=True)
        report_path.unlink(missing_ok=True)

    if not merged_dir.exists():
        raise FileNotFoundError(f"Merged model directory is missing. Run 07_export_model.py --offline first: {merged_dir}")
    if not any(merged_dir.iterdir()):
        raise RuntimeError(
            "Merged model directory exists but is empty. "
            f"Rerun export with --restart and confirm files are written: {merged_dir}"
        )
    if not converter.exists():
        raise FileNotFoundError(f"llama.cpp converter is missing: {converter}")

    gguf_dir.mkdir(parents=True, exist_ok=True)
    quantizer = find_quantizer(llama_cpp_dir)
    if quantizer is None and args.build_llama_cpp:
        build_llama_cpp(llama_cpp_dir, args.jobs)
        quantizer = find_quantizer(llama_cpp_dir)
    if quantizer is None:
        write_json(
            report_path,
            {
                "timestamp_utc": now_utc(),
                "status": "skipped_missing_quantizer",
                "llama_cpp_dir": str(llama_cpp_dir),
                "message": "llama-quantize was not found. Re-run with --build-llama-cpp or build llama.cpp manually.",
            },
        )
        print("llama-quantize was not found.")
        print("Build locally with:")
        print("  python scripts/08_convert_merged_to_gguf.py --build-llama-cpp")
        return 1

    if not intermediate_gguf.exists() or args.restart:
        run_command(
            [
                sys.executable,
                str(converter),
                str(merged_dir),
                "--outfile",
                str(intermediate_gguf),
                "--outtype",
                args.outtype,
                "--model-name",
                "qwen2_5_ar_domain",
            ]
        )

    quantization = str(cfg["gguf_quantization"])
    if quantization.lower() in {"f16", args.outtype.lower()}:
        shutil.copy2(intermediate_gguf, final_gguf)
    else:
        run_command([str(quantizer), str(intermediate_gguf), str(final_gguf), quantization])

    write_json(
        report_path,
        {
            "timestamp_utc": now_utc(),
            "status": "gguf_created",
            "merged_dir": str(merged_dir),
            "llama_cpp_dir": str(llama_cpp_dir),
            "converter": str(converter),
            "quantizer": str(quantizer),
            "intermediate_gguf": str(intermediate_gguf),
            "final_gguf": str(final_gguf),
            "quantization": quantization,
        },
    )
    print(f"Wrote GGUF: {final_gguf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
