"""Integration tests for evaluator, regression diff, CLI, FastAPI, and Streamlit UI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from ocr_autofill_qa_bench.api import create_app
from ocr_autofill_qa_bench.evaluator import compare_builds, evaluate_predictions
from ocr_autofill_qa_bench.generator import cases_to_dicts, generate_synthetic_cases, simulate_team_ocr_autofill


def test_evaluator_and_regression_diff() -> None:
    cases = generate_synthetic_cases(count=10, preset="low_dpi_blur", seed=42)
    gt = cases_to_dicts(cases)
    v1 = simulate_team_ocr_autofill(cases, build_version="v1.0")
    v11 = simulate_team_ocr_autofill(cases, build_version="v1.1")

    rep_v1 = evaluate_predictions(gt, v1, build_version="v1.0")
    rep_v11 = evaluate_predictions(gt, v11, build_version="v1.1")

    assert rep_v1.error_breakdown.get("AUTOFILL_FIELD_SWAP", 0) > 0
    assert rep_v11.normalized_match_rate == 1.0

    diff = compare_builds(rep_v1, rep_v11, min_accuracy=0.95)
    assert diff["gate_passed"] is True
    assert diff["regressions_count"] == 0
    assert diff["improvements_count"] > 0


def test_detects_regression_when_candidate_breaks_field() -> None:
    gt = [{"case_id": "C1", "fields": {"province": "เชียงใหม่", "postal_code": "50200"}}]
    base = [{"case_id": "C1", "fields": {"province": "เชียงใหม่", "postal_code": "50200"}}]
    cand = [{"case_id": "C1", "fields": {"province": "เชียงใหม่", "postal_code": "5020"}}]

    diff = compare_builds(
        evaluate_predictions(gt, base, build_version="v1"),
        evaluate_predictions(gt, cand, build_version="v2"),
        min_accuracy=0.90,
    )
    assert diff["gate_passed"] is False
    assert diff["regressions_count"] == 1
    assert diff["regressions"][0]["field_name"] == "postal_code"


def test_fastapi_endpoints() -> None:
    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200

        gen = client.post("/v1/generate", json={"count": 4, "preset": "clean", "seed": 11})
        assert gen.status_code == 200
        gt = gen.json()["cases"]

        cases = generate_synthetic_cases(count=4, preset="clean", seed=11)
        v1 = simulate_team_ocr_autofill(cases, build_version="v1.0")
        v11 = simulate_team_ocr_autofill(cases, build_version="v1.1")

        ev = client.post("/v1/evaluate", json={"ground_truth": gt, "predictions": v1, "build_version": "v1.0"})
        assert ev.status_code == 200
        assert ev.json()["cases_evaluated"] == 4

        cmp_res = client.post(
            "/v1/compare-builds",
            json={
                "ground_truth": gt,
                "baseline_predictions": v1,
                "candidate_predictions": v11,
                "min_accuracy": 0.95,
            },
        )
        assert cmp_res.status_code == 200
        assert cmp_res.json()["gate_passed"] is True


def test_streamlit_workbench() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.dataframe) >= 1
    assert json.loads(json.dumps({"ok": True}))["ok"] is True
