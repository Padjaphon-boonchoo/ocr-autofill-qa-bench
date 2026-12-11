"""Unit tests for Thai text normalization, CER, format validation, and synthetic form generator."""

from __future__ import annotations

from ocr_autofill_qa_bench.generator import generate_synthetic_cases, render_form_png_bytes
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
    assert is_valid_thai_national_id("1100702345676") is True
    assert is_valid_thai_national_id("๑๑๐๐๗๐๒๓๔๕๖๗๖") is True
    assert is_valid_thai_national_id("1100702345671") is False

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
