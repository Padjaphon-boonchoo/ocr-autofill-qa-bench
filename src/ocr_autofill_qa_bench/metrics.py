"""Thai-aware text normalization, edit-distance CER, format validators, and error taxonomy."""

from __future__ import annotations

import calendar
import re
import unicodedata
from typing import Literal

ErrorCategory = Literal[
    "OK",
    "NORMALIZED_OK",
    "MISSING",
    "AUTOFILL_FIELD_SWAP",
    "THAI_DIGIT_MISMATCH",
    "TONE_OR_VOWEL_DRIFT",
    "TRUNCATED",
    "FORMAT_INVALID",
    "VALUE_MISMATCH",
]

_THAI_TO_ARABIC = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_THAI_DIGIT_RE = re.compile(r"[\u0e50-\u0e59]")
_DIGIT_FIELDS = frozenset({"national_id", "phone", "postal_code", "birth_date", "issue_date", "expiry_date"})
_BE_OFFSET = 543
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_MULTI_SPACE_RE = re.compile(r"\s+")
# Thai combining vowels & tone marks (Sara I..Uee, Mai Han-Akat, tone marks, etc.)
_THAI_COMBINING_RE = re.compile(r"[\u0e31\u0e34-\u0e3a\u0e47-\u0e4e]")
_BE_DATE_RE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")
_THAI_PHONE_RE = re.compile(r"^0[68923457]\d{7,8}$")
_POSTAL_RE = re.compile(r"^\d{5}$")


def normalize_thai_text(text: str | None) -> str:
    """Normalize Thai Unicode (NFC, Sara Am), Thai digits, zero-width chars, and whitespace."""
    if text is None:
        return ""
    cleaned = _ZERO_WIDTH_RE.sub("", str(text))
    # Combine decomposed Nikhahit + Sara Aa into canonical Sara Am before NFC
    cleaned = cleaned.replace("\u0e4d\u0e32", "\u0e33")
    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = cleaned.translate(_THAI_TO_ARABIC)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def strip_thai_diacritics(text: str) -> str:
    """Strip Thai combining vowels and tone marks to detect diacritic-drop OCR errors."""
    return _THAI_COMBINING_RE.sub("", normalize_thai_text(text))


def levenshtein_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance in O(min(|a|, |b|)) space."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(reference: str | None, hypothesis: str | None, *, normalize: bool = True) -> float:
    """Compute Character Error Rate (edits / max(1, len(reference)))."""
    ref = normalize_thai_text(reference) if normalize else (reference or "")
    hyp = normalize_thai_text(hypothesis) if normalize else (hypothesis or "")
    if not ref and not hyp:
        return 0.0
    if not ref:
        return 1.0
    edits = levenshtein_distance(ref, hyp)
    return round(edits / len(ref), 4)


def is_valid_thai_national_id(value: str | None) -> bool:
    """Validate a 13-digit Thai National ID: no leading 0 and a correct MOD-11 check digit.

    Leading digit 9 is accepted because this bench's synthetic generator reserves it for test IDs
    (it lies outside the 1-8 person-type categories), so fixtures can never collide with a real citizen.
    """
    digits = re.sub(r"\D", "", normalize_thai_text(value))
    if len(digits) != 13 or digits[0] == "0":
        return False
    nums = [int(c) for c in digits]
    weighted = sum(nums[i] * (13 - i) for i in range(12))
    return (11 - (weighted % 11)) % 10 == nums[12]


def is_valid_thai_date(value: str | None) -> bool:
    """Validate a real calendar DD/MM/YYYY date in Buddhist Era (2400-2600) or CE (1900-2100).

    Buddhist Era years are converted to CE (minus 543) so month lengths and leap years are exact
    (e.g. 29/02/2543 = 29/02/2000 is valid, 29/02/2542 = 1999 and 31/02 are not).
    """
    norm = normalize_thai_text(value)
    match = _BE_DATE_RE.match(norm)
    if not match:
        return False
    day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if 2400 <= year <= 2600:
        ce_year = year - _BE_OFFSET
    elif 1900 <= year <= 2100:
        ce_year = year
    else:
        return False
    if not 1 <= month <= 12:
        return False
    return 1 <= day <= calendar.monthrange(ce_year, month)[1]


def validate_field_format(field_name: str, value: str | None) -> bool:
    """Validate domain-specific format constraints for Thai government form fields."""
    norm = normalize_thai_text(value)
    if not norm:
        return False
    if field_name == "national_id":
        return is_valid_thai_national_id(norm)
    if field_name in ("birth_date", "issue_date", "expiry_date"):
        return is_valid_thai_date(norm)
    if field_name == "phone":
        digits = re.sub(r"\D", "", norm)
        return bool(_THAI_PHONE_RE.match(digits))
    if field_name == "postal_code":
        return bool(_POSTAL_RE.match(norm))
    return True


def classify_field_error(
    field_name: str,
    expected: str | None,
    predicted: str | None,
    *,
    other_expected_values: dict[str, str],
) -> ErrorCategory:
    """Classify why a predicted OCR/Autofill field differs from ground truth."""
    exp_raw = (expected or "").strip()
    pred_raw = (predicted or "").strip()
    exp_norm = normalize_thai_text(exp_raw)
    pred_norm = normalize_thai_text(pred_raw)

    if exp_raw == pred_raw:
        return "OK" if validate_field_format(field_name, pred_raw) else "FORMAT_INVALID"

    if not pred_norm and exp_norm:
        return "MISSING"

    if exp_norm == pred_norm:
        return "NORMALIZED_OK" if validate_field_format(field_name, pred_norm) else "FORMAT_INVALID"

    # Check if Autofill mapped a value from a different field in the same document
    for other_field, other_val in other_expected_values.items():
        if other_field != field_name and pred_norm and pred_norm == normalize_thai_text(other_val):
            return "AUTOFILL_FIELD_SWAP"

    # Only blame Thai digits when the raw prediction actually contains Thai digits (๐-๙)
    # but still differs from ground truth after digit normalization.
    if field_name in _DIGIT_FIELDS and _THAI_DIGIT_RE.search(pred_raw):
        return "THAI_DIGIT_MISMATCH"

    if len(pred_norm) < len(exp_norm) and exp_norm.startswith(pred_norm):
        return "TRUNCATED"

    if strip_thai_diacritics(exp_norm) == strip_thai_diacritics(pred_norm):
        return "TONE_OR_VOWEL_DRIFT"

    return "VALUE_MISMATCH"
