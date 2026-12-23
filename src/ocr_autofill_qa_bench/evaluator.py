"""Field-level OCR & Autofill evaluation and build-to-build regression diffing."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from ocr_autofill_qa_bench.metrics import (
    ErrorCategory,
    classify_field_error,
    compute_cer,
    validate_field_format,
)


class RecordSchemaError(ValueError):
    """Raised when a ground-truth or predictions JSON payload does not match the expected schema."""


def validate_records(records: Any, *, label: str = "predictions") -> list[dict[str, Any]]:
    """Validate a ground-truth/predictions payload and return it as a list of records.

    Expected schema (same for ground truth and predictions)::

        [{"case_id": "GOV-001", "fields": {"national_id": "...", "full_name": "...", ...}}, ...]

    ``case_id`` must be a non-empty string, unique per file; ``fields`` maps field names to
    string values (``null`` is allowed and treated as an empty/missing value).
    """
    if not isinstance(records, list):
        raise RecordSchemaError(f"{label}: expected a JSON array of records, got {type(records).__name__}")
    seen: set[str] = set()
    for idx, rec in enumerate(records):
        where = f"{label}[{idx}]"
        if not isinstance(rec, dict):
            raise RecordSchemaError(f"{where}: expected an object, got {type(rec).__name__}")
        case_id = rec.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise RecordSchemaError(f"{where}: 'case_id' must be a non-empty string")
        if case_id in seen:
            raise RecordSchemaError(f"{where}: duplicate case_id {case_id!r}")
        seen.add(case_id)
        fields = rec.get("fields")
        if not isinstance(fields, dict):
            raise RecordSchemaError(f"{where} ({case_id}): 'fields' must be an object of field_name -> string")
        for name, value in fields.items():
            if value is not None and not isinstance(value, str):
                raise RecordSchemaError(
                    f"{where} ({case_id}): field {name!r} must be a string or null, got {type(value).__name__}"
                )
    return records


@dataclass(frozen=True)
class FieldEvaluation:
    """Evaluation result for a single form field in one test case."""

    case_id: str
    field_name: str
    expected: str
    predicted: str
    exact_match: bool
    normalized_match: bool
    cer: float
    format_valid: bool
    error_type: ErrorCategory


@dataclass(frozen=True)
class EvaluationReport:
    """Aggregate QA evaluation metrics across all cases and fields."""

    build_version: str
    cases_evaluated: int
    total_fields: int
    exact_match_rate: float
    normalized_match_rate: float
    mean_cer: float
    format_valid_rate: float
    error_breakdown: dict[str, int]
    per_field_accuracy: dict[str, float]
    field_results: tuple[FieldEvaluation, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into JSON-compatible dictionary."""
        return {
            "build_version": self.build_version,
            "cases_evaluated": self.cases_evaluated,
            "total_fields": self.total_fields,
            "exact_match_rate": self.exact_match_rate,
            "normalized_match_rate": self.normalized_match_rate,
            "mean_cer": self.mean_cer,
            "format_valid_rate": self.format_valid_rate,
            "error_breakdown": self.error_breakdown,
            "per_field_accuracy": self.per_field_accuracy,
            "field_results": [asdict(item) for item in self.field_results],
        }


def evaluate_predictions(
    ground_truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    build_version: str = "candidate",
) -> EvaluationReport:
    """Evaluate OCR/Autofill predictions against Ground Truth cases."""
    pred_by_case: dict[str, dict[str, str]] = {
        str(p["case_id"]): {str(k): str(v or "") for k, v in dict(p.get("fields", {})).items()} for p in predictions
    }

    results: list[FieldEvaluation] = []
    error_counts: Counter[str] = Counter()
    field_passes: dict[str, list[bool]] = defaultdict(list)

    for gt_case in ground_truth:
        case_id = str(gt_case["case_id"])
        gt_fields = {str(k): str(v or "") for k, v in dict(gt_case.get("fields", {})).items()}
        pred_fields = pred_by_case.get(case_id, {})

        for field_name, expected in gt_fields.items():
            predicted = pred_fields.get(field_name, "")
            category = classify_field_error(
                field_name,
                expected,
                predicted,
                other_expected_values=gt_fields,
            )
            exact_ok = expected.strip() == predicted.strip() and validate_field_format(field_name, predicted)
            norm_ok = category in ("OK", "NORMALIZED_OK")
            cer = compute_cer(expected, predicted, normalize=True)
            fmt_ok = validate_field_format(field_name, predicted)

            error_counts[category] += 1
            field_passes[field_name].append(norm_ok)
            results.append(
                FieldEvaluation(
                    case_id=case_id,
                    field_name=field_name,
                    expected=expected,
                    predicted=predicted,
                    exact_match=exact_ok,
                    normalized_match=norm_ok,
                    cer=cer,
                    format_valid=fmt_ok,
                    error_type=category,
                )
            )

    total = len(results)
    if total == 0:
        return EvaluationReport(
            build_version=build_version,
            cases_evaluated=0,
            total_fields=0,
            exact_match_rate=0.0,
            normalized_match_rate=0.0,
            mean_cer=0.0,
            format_valid_rate=0.0,
            error_breakdown={},
            per_field_accuracy={},
            field_results=(),
        )

    exact_rate = round(sum(1 for r in results if r.exact_match) / total, 4)
    norm_rate = round(sum(1 for r in results if r.normalized_match) / total, 4)
    mean_cer = round(sum(r.cer for r in results) / total, 4)
    fmt_rate = round(sum(1 for r in results if r.format_valid) / total, 4)
    per_field = {k: round(sum(1 for ok in vals if ok) / len(vals), 4) for k, vals in sorted(field_passes.items())}

    return EvaluationReport(
        build_version=build_version,
        cases_evaluated=len(ground_truth),
        total_fields=total,
        exact_match_rate=exact_rate,
        normalized_match_rate=norm_rate,
        mean_cer=mean_cer,
        format_valid_rate=fmt_rate,
        error_breakdown=dict(sorted(error_counts.items())),
        per_field_accuracy=per_field,
        field_results=tuple(results),
    )


def compare_builds(
    baseline: EvaluationReport,
    candidate: EvaluationReport,
    *,
    min_accuracy: float = 0.90,
) -> dict[str, Any]:
    """Compare two evaluation reports to surface field-level regressions and improvements."""
    base_map = {(r.case_id, r.field_name): r for r in baseline.field_results}
    cand_map = {(r.case_id, r.field_name): r for r in candidate.field_results}

    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []

    for key, cand_r in cand_map.items():
        base_r = base_map.get(key)
        if base_r is None:
            continue
        if base_r.normalized_match and not cand_r.normalized_match:
            regressions.append(
                {
                    "case_id": cand_r.case_id,
                    "field_name": cand_r.field_name,
                    "expected": cand_r.expected,
                    "baseline_pred": base_r.predicted,
                    "candidate_pred": cand_r.predicted,
                    "error_type": cand_r.error_type,
                }
            )
        elif not base_r.normalized_match and cand_r.normalized_match:
            improvements.append(
                {
                    "case_id": cand_r.case_id,
                    "field_name": cand_r.field_name,
                    "baseline_error": base_r.error_type,
                    "candidate_error": cand_r.error_type,
                }
            )

    delta_pp = round((candidate.normalized_match_rate - baseline.normalized_match_rate) * 100, 2)
    cer_delta = round(candidate.mean_cer - baseline.mean_cer, 4)
    gate_passed = (len(regressions) == 0) and (candidate.normalized_match_rate >= min_accuracy)

    return {
        "baseline_version": baseline.build_version,
        "candidate_version": candidate.build_version,
        "baseline_accuracy": baseline.normalized_match_rate,
        "candidate_accuracy": candidate.normalized_match_rate,
        "accuracy_delta_pp": delta_pp,
        "baseline_cer": baseline.mean_cer,
        "candidate_cer": candidate.mean_cer,
        "cer_delta": cer_delta,
        "regressions_count": len(regressions),
        "improvements_count": len(improvements),
        "gate_passed": gate_passed,
        "regressions": regressions,
        "improvements": improvements,
    }
