# OCR & Autofill QA Regression Bench

Automated QA bench for **Thai OCR & Autofill Systems**: generates zero-PDPA synthetic government form test images with scan degradations, evaluates field-level accuracy and Thai Character Error Rate (CER), classifies failure modes (`AUTOFILL_FIELD_SWAP`, `TONE_OR_VOWEL_DRIFT`, `THAI_DIGIT_MISMATCH`), and gates releases via build-to-build regression diffs.

[![CI](https://github.com/Padjaphon-boonchoo/ocr-autofill-qa-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Padjaphon-boonchoo/ocr-autofill-qa-bench/actions/workflows/ci.yml)

## Why This Tool

QA teams testing OCR and Autofill pipelines on Thai government documents face recurring bottlenecks:
1. Real citizen documents cannot be safely reused in test fixtures due to PDPA constraints.
2. Generic string-equality checks fail on harmless Thai Unicode variants (decomposed Sara Am `\u0e4d\u0e32`, Thai digits `๐-๙`, zero-width spaces) while missing critical Autofill mapping swaps (e.g., `district` mapped into `province`).
3. Release checks need fast build-to-build regression gates before shipping new OCR models or Autofill rules.

## Workflow Architecture

```mermaid
flowchart LR
    GEN["Synthetic Gov-Form Generator (Pillow + MOD-11 IDs)"] --> IMG["Degraded PNG Scans + Ground Truth JSON"]
    IMG --> TEAM["Team OCR / Autofill Output (JSON)"]
    TEAM --> NORM["Thai Normalization (NFC, Sara Am, Thai Digits, Zero-Width Strip)"]
    NORM --> EVAL["Field Evaluator (CER, MOD-11, B.E. Date, Error Taxonomy)"]
    EVAL --> DIFF["Build Regression Diff (v1.0 vs v1.1 + CI Exit Gate)"]
```

## Benchmark Demo (`uv run qa-bench demo`)

Measured across 12 synthetic Thai gov-form cases (108 fields):

| Build | Exact Match | Normalized Match | Mean CER | Format Valid | Gate Status |
|---|---:|---:|---:|---:|---|
| `v1.0` (baseline) | 76.85% | 87.96% | 0.1033 | 95.37% | Baseline |
| `v1.1` (candidate) | **99.07%** | **100.00%** | **0.0000** | **100.00%** | **PASSED (+12.04 pp, 0 regressions)** |

## Quickstart

```zsh
# 1. Install dependencies
uv sync

# 2. Run built-in v1.0 vs v1.1 Thai OCR/Autofill regression demo
uv run qa-bench demo

# 3. Generate synthetic degraded PNG test pack + ground_truth.json
uv run qa-bench generate --out data/runs/sample --count 10 --preset skewed_scan

# 4. Evaluate your team's OCR/Autofill JSON against Ground Truth (+ CI gate)
uv run qa-bench evaluate --gt data/runs/sample/ground_truth.json --pred team_pred.json --min-accuracy 0.95

# 5. Launch Streamlit QA Workbench or FastAPI service
uv run streamlit run app.py
uv run uvicorn ocr_autofill_qa_bench.api:app --reload
```

## Quality Checks

```zsh
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```
