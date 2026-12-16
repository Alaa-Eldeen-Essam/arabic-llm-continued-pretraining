# Qwen2.5 Arabic Domain Continued-Pretraining Pipeline

This is a WSL-first, phase-based pipeline for preparing an unlabeled Arabic
reference corpus and continued-pretraining `Qwen2.5-3B-Instruct` with Unsloth.

Put the source documents (PDF, DOCX, DOC, TXT, images) in:

`data/source/` inside the project (or any folder set in `SOURCE_ROOT`)

All outputs, models, caches, logs, and temporary files stay under this project:

`/path/to/arabic-llm-pipeline`


## Results (one real training run)

| | |
|---|---|
| Source documents | 304 files, 3.19 GB (PDF, DOCX, DOC, TXT) |
| Arabic OCR | 12,194 pages → 11,496 clean pages after cleaning |
| Dataset | 70 documents → JSONL (67 train / 3 validation), 19.7 MB of text |
| Training | LoRA continued pretraining of Qwen2.5-3B-Instruct (4-bit, Unsloth), 1 epoch, 102 steps, 67 min on one RTX 3060 Laptop GPU (6 GB) |
| Training loss | 2.82 → 2.52 |

![Training loss curve](docs/images/training_loss_curve.png)

![Pipeline overview](docs/images/pipeline_overview.png)

## Design Rules

- Each numbered script is standalone and can be run independently after its
  previous phase output exists.
- Scripts validate only their direct inputs and write only their own outputs.
- Rerunning a script resumes or skips from the latest safe output by default.
- Use `--restart` only when you intentionally want to rebuild that phase output.
- PDFs are OCRed through rendered images and Tesseract. No PyMuPDF embedded text
  extraction is used.
- Conda environment creation and system package installation require internet
  unless the packages are already cached locally.
- The only phase that should use the internet is `05_download_model.py`, and it
  refuses to download unless `--allow-download` is passed.
- The training dataset is plain JSONL with a single `text` field, suitable for
  continued pretraining on unlabeled text.

## Phase Map

1. `scripts/00_check_wsl_environment.py`
   Checks WSL, conda, Tesseract, Poppler, CUDA visibility, project-local cache
   paths, and source folder availability.

2. `scripts/01_build_inventory.py`
   Builds `data/inventory/source_manifest.jsonl` with hashes, file types, and
   relative paths for all source files.

3. `scripts/02_extract_text_ocr.py`
   Extracts text to `data/ocr_raw/pages.jsonl`. PDFs and images are OCRed with
   Tesseract; TXT and DOCX are read directly; legacy DOC uses `antiword` or
   `catdoc` if installed. The script appends each completed page immediately,
   resumes partially completed PDFs from the next page, shows terminal progress
   bars for documents and PDF pages, and writes progress/ETA to
   `data/reports/ocr_progress.json`.

4. `scripts/03_clean_text.py`
   Normalizes Arabic OCR text, removes zero-width marks/tashkeel if configured,
   and removes repeated page headers/footers.

5. `scripts/04_build_dataset.py`
   Converts cleaned pages into train/validation JSONL samples.

6. `scripts/05_download_model.py`
   Downloads the base model into `models/base` only when explicitly allowed.

7. `scripts/06_train_unsloth_cpt.py`
   Runs Unsloth LoRA continued pretraining from local model and dataset files.
   If interrupted, it resumes from the latest `checkpoint-*` folder by default.

8. `scripts/07_export_model.py`
   Exports the adapter to a merged Hugging Face model. GGUF is skipped by
   default because conversion may require llama.cpp and package installation.

9. `scripts/08_convert_merged_to_gguf.py`
   Converts the merged Hugging Face model into GGUF using the local llama.cpp
   checkout. It can build local llama.cpp with CMake when `--build-llama-cpp`
   is passed.

10. `scripts/08_create_ollama_modelfile.py`
    Creates an Ollama `Modelfile` for the GGUF created by
    `08_convert_merged_to_gguf.py`.

11. `scripts/09_smoke_test_model.py`
    Checks exported artifacts and optionally runs a local Ollama prompt.

## Offline-Safe Order

Before downloads are available, run only:

```bash
cd "/path/to/arabic-llm-pipeline"
conda activate qwen_cpt
python scripts/00_check_wsl_environment.py
python scripts/01_build_inventory.py
```

Run OCR only after Tesseract Arabic and Poppler are installed in WSL:

```bash
python scripts/02_extract_text_ocr.py
python scripts/03_clean_text.py
python scripts/04_build_dataset.py
```

Check OCR progress without doing OCR work:

```bash
python scripts/02_extract_text_ocr.py --status-only
```

Resume OCR after stopping:

```bash
python scripts/02_extract_text_ocr.py
```

This resumes from the next unprocessed page inside a PDF, not just the next
file.

If WSL kills the process on large PDFs, retry with lower DPI:

```bash
python scripts/02_extract_text_ocr.py --dpi 200
```

Restart OCR from zero:

```bash
python scripts/02_extract_text_ocr.py --restart
```

When internet credits are available, download explicitly:

```bash
python scripts/05_download_model.py --allow-download
```

Training and export should be run only after the dataset and local model exist:

```bash
python scripts/06_train_unsloth_cpt.py --offline
python scripts/07_export_model.py --offline
```

GGUF conversion is the required step between merged-model export and Ollama
Modelfile creation. It is intentionally separate from `07_export_model.py`
because it depends on a local llama.cpp checkout and built conversion tools.
If the checkout already exists, this command can build it locally without
downloading model files:

```bash
python scripts/08_convert_merged_to_gguf.py --build-llama-cpp
```

Only after a `.gguf` file exists in `models/gguf`, create the Ollama Modelfile
and run the smoke check:

```bash
python scripts/08_create_ollama_modelfile.py
python scripts/09_smoke_test_model.py
```

To rebuild any phase intentionally, add `--restart` to that phase command. For
the model download phase, use `--restart --allow-download` because rebuilding
requires internet.

## Configuration

- Paths: `configs/paths.yaml`
- OCR, dataset, model, training, and Ollama settings: `configs/training.yaml`
- Project-local cache variables: `.env.example`
