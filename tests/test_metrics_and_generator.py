"""Unit tests for Thai text normalization, CER, format validation, and synthetic form generator."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import pytest

from ocr_autofill_qa_bench.evaluator import RecordSchemaError, validate_records
from ocr_autofill_qa_bench.generator import (
    SYNTHETIC_ID_PREFIX,
    SyntheticFormCase,
    generate_synthetic_cases,
    render_form_png_bytes,
)
from ocr_autofill_qa_bench.metrics import (
    classify_field_error,
    compute_cer,
    is_valid_thai_date,
    is_valid_thai_national_id,
    normalize_thai_text,
)


def test_thai_unicode_and_digit_normalization() -> None:
    raw = "สมชาย  สุขส\u0e4d\u0e32ราญ\u200b ๑๒๓"
    assert normalize_thai_text(raw) == "สมชาย สุขสำราญ 123"
    assert compute_cer("สุขสำราญ", "สุขส\u0e4d\u0e32ราญ\u200b", normalize=True) == 0.0


def test_thai_id_and_buddhist_era_date_validators() -> None:
    # Synthetic test-range IDs (leading 9) only; never a real-looking citizen ID in fixtures.
    assert is_valid_thai_national_id("9100702345671") is True
    assert is_valid_thai_national_id("๙๑๐๐๗๐๒๓๔๕๖๗๑") is True
    assert is_valid_thai_national_id("9100702345672") is False
    assert is_valid_thai_national_id("0100702345671") is False

    assert is_valid_thai_date("15/08/2538") is True
    assert is_valid_thai_date("๑๕/๐๘/๒๕๓๘") is True
    assert is_valid_thai_date("99/13/2538") is False


def test_error_taxonomy_classification() -> None:
    gt = {
        "full_name": "สมชาย ใจดี",
        "district": "ห้วยขวาง",
        "province": "กรุงเทพมหานคร",
        "postal_code": "10310",
    }
    swap = classify_field_error("district", "ห้วยขวาง", "กรุงเทพมหานคร", other_expected_values=gt)
    assert swap == "AUTOFILL_FIELD_SWAP"
    trunc = classify_field_error("full_name", "สมชาย ใจดี", "สมชาย", other_expected_values=gt)
    assert trunc == "TRUNCATED"
    tone = classify_field_error("full_name", "นาย ก้องเกียรติ", "นาย กองเกียรติ", other_expected_values=gt)
    assert tone == "TONE_OR_VOWEL_DRIFT"
    assert classify_field_error("postal_code", "10310", "", other_expected_values=gt) == "MISSING"


def test_synthetic_generator_produces_valid_ids_and_png() -> None:
    cases = generate_synthetic_cases(count=5, preset="skewed_scan", seed=7)
    assert len(cases) == 5
    for case in cases:
        assert is_valid_thai_national_id(case.fields["national_id"]) is True
        assert is_valid_thai_date(case.fields["birth_date"]) is True

    png_bytes = render_form_png_bytes(cases[0])
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"


def test_generated_ids_are_synthetic_range() -> None:
    cases = generate_synthetic_cases(count=50, preset="clean", seed=3)
    assert all(c.fields["national_id"].startswith(str(SYNTHETIC_ID_PREFIX)) for c in cases)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("31/02/2538", False),  # February never has 31 days
        ("30/02/2543", False),
        ("29/02/2543", True),  # 2543 BE = 2000 CE, leap year
        ("29/02/2542", False),  # 2542 BE = 1999 CE, not leap
        ("29/02/2544", False),  # 2544 BE = 2001 CE, not leap (a naive BE-year leap check would accept it)
        ("29/02/2000", True),
        ("31/04/2538", False),
        ("31/12/2538", True),
        ("00/01/2538", False),
        ("15/08/1800", False),
    ],
)
def test_thai_date_uses_real_calendar(value: str, expected: bool) -> None:
    assert is_valid_thai_date(value) is expected


def test_digit_field_errors_without_thai_digits_are_not_thai_digit_mismatch() -> None:
    gt = {"postal_code": "10310", "phone": "0812345678"}
    # Truncated Arabic digits: a truncation, not a Thai-digit issue
    assert classify_field_error("postal_code", "10310", "1031", other_expected_values=gt) == "TRUNCATED"
    # Wrong Arabic digit: plain value mismatch
    assert classify_field_error("phone", "0812345678", "0812345679", other_expected_values=gt) == "VALUE_MISMATCH"
    # Thai digits present AND wrong after normalization: genuine Thai-digit mismatch
    assert classify_field_error("postal_code", "10310", "๑๐๓๑๙", other_expected_values=gt) == "THAI_DIGIT_MISMATCH"
    # Thai digits that normalize to the right value are fine
    assert classify_field_error("postal_code", "10310", "๑๐๓๑๐", other_expected_values=gt) == "NORMALIZED_OK"


def test_noisy_fax_render_is_reproducible_across_processes() -> None:
    case = SyntheticFormCase(case_id="GOV-001", preset="noisy_fax", fields={"postal_code": "10310"})
    code = (
        "import hashlib;"
        "from ocr_autofill_qa_bench.generator import SyntheticFormCase, render_form_png_bytes;"
        "c = SyntheticFormCase(case_id='GOV-001', preset='noisy_fax', fields={'postal_code': '10310'});"
        "print(hashlib.sha256(render_form_png_bytes(c)).hexdigest())"
    )
    digests = {
        subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            capture_output=True,
            text=True,
            env={"PYTHONHASHSEED": str(seed), "PATH": ""},
        ).stdout.strip()
        for seed in (1, 2)
    }
    assert len(digests) == 1
    assert digests == {hashlib.sha256(render_form_png_bytes(case)).hexdigest()}


def test_validate_records_rejects_bad_schema() -> None:
    good = [{"case_id": "GOV-001", "fields": {"postal_code": "10310", "phone": None}}]
    assert validate_records(good) == good
    for bad in (
        {"case_id": "GOV-001"},
        [{"fields": {}}],
        [{"case_id": "GOV-001", "fields": ["x"]}],
        [{"case_id": "GOV-001", "fields": {"postal_code": 10310}}],
        [{"case_id": "A", "fields": {}}, {"case_id": "A", "fields": {}}],
    ):
        with pytest.raises(RecordSchemaError):
            validate_records(bad)


def test_cli_evaluate_reports_clear_error_for_bad_predictions(tmp_path) -> None:
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps([{"case_id": "GOV-001", "fields": {"postal_code": "10310"}}]), encoding="utf-8")
    bad = tmp_path / "pred.json"
    bad.write_text(json.dumps({"GOV-001": {"postal_code": "10310"}}), encoding="utf-8")
    cmd = [sys.executable, "-m", "ocr_autofill_qa_bench.cli", "evaluate", "--gt", str(gt)]
    res = subprocess.run([*cmd, "--pred", str(bad)], capture_output=True, text=True)
    assert res.returncode != 0
    assert "expected a JSON array" in res.stderr
    missing = subprocess.run([*cmd, "--pred", str(tmp_path / "nope.json")], capture_output=True, text=True)
    assert missing.returncode != 0
    assert "not found" in missing.stderr
