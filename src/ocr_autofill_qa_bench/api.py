"""FastAPI REST service for OCR & Autofill QA evaluation and build regression diffing."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from ocr_autofill_qa_bench import __version__
from ocr_autofill_qa_bench.evaluator import compare_builds, evaluate_predictions
from ocr_autofill_qa_bench.generator import ScanPreset, cases_to_dicts, generate_synthetic_cases


class GenerateRequest(BaseModel):
    """Request payload for generating synthetic Thai gov-form ground truth."""

    count: int = Field(default=6, ge=1, le=100)
    preset: ScanPreset = "skewed_scan"
    seed: int = 42


class EvaluateRequest(BaseModel):
    """Request payload to evaluate OCR/Autofill predictions against ground truth."""

    ground_truth: list[dict[str, Any]]
    predictions: list[dict[str, Any]]
    build_version: str = "candidate"


class CompareBuildsRequest(BaseModel):
    """Request payload to compare baseline vs candidate OCR/Autofill predictions."""

    ground_truth: list[dict[str, Any]]
    baseline_predictions: list[dict[str, Any]]
    candidate_predictions: list[dict[str, Any]]
    baseline_version: str = "v1.0"
    candidate_version: str = "v1.1"
    min_accuracy: float = Field(default=0.90, ge=0.0, le=1.0)


def create_app() -> FastAPI:
    """Create and configure the OCR/Autofill QA Bench FastAPI app."""
    app = FastAPI(
        title="OCR & Autofill QA Bench",
        description="Thai-aware field-level OCR/Autofill evaluator and regression diff API.",
        version=__version__,
    )

    @app.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/v1/generate", tags=["generator"])
    def generate(payload: GenerateRequest) -> dict[str, Any]:
        cases = generate_synthetic_cases(count=payload.count, preset=payload.preset, seed=payload.seed)
        return {"count": len(cases), "cases": cases_to_dicts(cases)}

    @app.post("/v1/evaluate", tags=["evaluation"])
    def evaluate(payload: EvaluateRequest) -> dict[str, Any]:
        report = evaluate_predictions(
            payload.ground_truth,
            payload.predictions,
            build_version=payload.build_version,
        )
        return report.to_dict()

    @app.post("/v1/compare-builds", tags=["regression"])
    def compare(payload: CompareBuildsRequest) -> dict[str, Any]:
        base_rep = evaluate_predictions(
            payload.ground_truth,
            payload.baseline_predictions,
            build_version=payload.baseline_version,
        )
        cand_rep = evaluate_predictions(
            payload.ground_truth,
            payload.candidate_predictions,
            build_version=payload.candidate_version,
        )
        return compare_builds(base_rep, cand_rep, min_accuracy=payload.min_accuracy)

    return app


app = create_app()
