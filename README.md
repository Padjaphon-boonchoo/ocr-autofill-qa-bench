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
    IMG --> TEAM["OCR / Autofill Predictions JSON (your system, or simulated demo builds)"]
    TEAM --> NORM["Thai Normalization (NFC, Sara Am, Thai Digits, Zero-Width Strip)"]
    NORM --> EVAL["Field Evaluator (CER, MOD-11, B.E. Date, Error Taxonomy)"]
    EVAL --> DIFF["Build Regression Diff (v1.0 vs v1.1 + CI Exit Gate)"]
```

## Simulated Regression Demo (`uv run qa-bench demo`)

> **These numbers are from a simulation, not from a real OCR engine.** Builds `v1.0` and `v1.1` are produced by
> `simulate_team_ocr_autofill` in `generator.py`: it copies the ground truth and injects a fixed, hand-coded set of
> failures (Thai digits, decomposed Sara Am / zero-width noise, district/province swap, dropped tone marks, truncated
> postal code, missing phone). No image is read. The table shows that the evaluator and the release gate catch those
> failures; it says nothing about how accurate any real OCR system is.

12 synthetic Thai gov-form cases (108 fields), seed 42:

| Simulated build | Exact Match | Normalized Match | Mean CER | Format Valid | Gate Status |
|---|---:|---:|---:|---:|---|
| `v1.0` (injected bugs) | 76.85% | 87.96% | 0.0719 | 95.37% | Baseline |
| `v1.1` (fewer injected bugs) | 99.07% | 100.00% | 0.0000 | 100.00% | PASSED (+12.04 pp, 0 regressions) |

## Quickstart

```zsh
# 1. Install dependencies
uv sync

# 2. Run the simulated v1.0 vs v1.1 regression demo (injected bugs, see above)
uv run qa-bench demo

# 3. Generate synthetic degraded PNG test pack + ground_truth.json (deterministic for a given --seed)
uv run qa-bench generate --out data/runs/sample --count 10 --preset skewed_scan --seed 42

# 4. Evaluate OCR/Autofill predictions against Ground Truth (+ CI gate)
uv run qa-bench evaluate --gt data/runs/sample/ground_truth.json --pred examples/team_pred.json --min-accuracy 0.95

# 5. Launch Streamlit QA Workbench or FastAPI service
uv run streamlit run app.py
uv run uvicorn ocr_autofill_qa_bench.api:app --reload
```

`examples/team_pred.json` is a hand-made sample for the step 3 pack (`--count 10 --seed 42`) with one autofill swap,
one dropped vowel mark, one truncated postal code, one missing phone and one ID written in Thai digits. Step 4 reports
94.44% normalized match and exits with code 1 because it is below `--min-accuracy 0.95`.

## Plugging In a Real OCR / Autofill System

1. Generate a test pack (step 3) or write your own `ground_truth.json`.
2. Run your OCR + Autofill pipeline on each PNG and write one predictions file in this schema (the same as ground
   truth, `preset` optional):

   ```json
   [
     {"case_id": "GOV-001", "fields": {"national_id": "9218196001331", "full_name": "สมชาย ศรีสุวรรณ", "postal_code": "10310"}},
     {"case_id": "GOV-002", "fields": {"national_id": "...", "phone": null}}
   ]
   ```

   - `case_id`: non-empty string, unique, matching the PNG name / ground-truth record.
   - `fields`: object of `field_name -> string` (`null` or a missing field counts as `MISSING`).
   - Cases missing from the predictions file are scored as all fields missing.
3. `uv run qa-bench evaluate --gt ground_truth.json --pred predictions.json [--baseline previous_build.json]`.
   Malformed files are rejected with a message naming the bad record. The Streamlit workbench (tab 2) and
   `POST /v1/evaluate` accept the same JSON.

## Synthetic Data Only

Every national ID the generator creates starts with `9`, outside the 1-8 person-type categories, and still passes the
MOD-11 check, so a fixture can never be a real citizen's ID. Names and addresses are drawn from a small fixed list.

## Quality Checks

```zsh
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```
