"""Streamlit QA Workbench for Thai OCR & Autofill Regression Testing."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from ocr_autofill_qa_bench.evaluator import RecordSchemaError, compare_builds, evaluate_predictions, validate_records
from ocr_autofill_qa_bench.generator import (
    ScanPreset,
    cases_to_dicts,
    generate_synthetic_cases,
    render_form_png_bytes,
    simulate_team_ocr_autofill,
)

st.set_page_config(page_title="OCR & Autofill QA Bench", layout="wide")
st.title("Thai OCR & Autofill QA Regression Bench")
st.caption("Synthetic Thai Gov-Form Generator, Thai-Aware Field & CER Evaluator, and Build-to-Build Regression Diff")
st.info(
    "Builds v1.0 / v1.1 are SIMULATED: predictions are ground truth with hand-coded OCR/Autofill bugs injected, "
    "not output from a real OCR engine. Upload your own predictions.json in tab 2 to evaluate a real system."
)

with st.sidebar:
    st.header("Test Suite Settings")
    num_cases = st.slider("Synthetic Cases", min_value=4, max_value=24, value=10)
    preset: ScanPreset = st.selectbox(
        "Scan Degradation Preset",
        options=["skewed_scan", "low_dpi_blur", "shadow_watermark", "noisy_fax", "clean"],
        index=0,
    )
    min_accuracy = st.slider("CI Gate Min Accuracy", min_value=0.50, max_value=1.00, value=0.95, step=0.01)

cases = generate_synthetic_cases(count=num_cases, preset=preset, seed=42)
gt_dicts = cases_to_dicts(cases)
sim_v1 = simulate_team_ocr_autofill(cases, build_version="v1.0")
sim_v11 = simulate_team_ocr_autofill(cases, build_version="v1.1")

tab_gen, tab_eval, tab_diff = st.tabs(
    ["1. Synthetic Test Generator", "2. Field-Level Evaluator", "3. Build Regression Diff"]
)

with tab_gen:
    selected_id = st.selectbox("Preview Synthetic Document", [c.case_id for c in cases])
    selected_case = next(c for c in cases if c.case_id == selected_id)
    c_img, c_json = st.columns([1.2, 1])
    with c_img:
        st.image(render_form_png_bytes(selected_case), caption=f"{selected_case.case_id} ({preset})", width="stretch")
    with c_json:
        st.subheader("Ground Truth JSON")
        st.json(selected_case.fields)
        st.download_button(
            "Download ground_truth.json",
            data=json.dumps(gt_dicts, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="ground_truth.json",
            mime="application/json",
        )

with tab_eval:
    st.subheader("Upload Team OCR/Autofill Output or Inspect Simulated Build")
    col_u1, col_u2 = st.columns(2)
    gt_file = col_u1.file_uploader("Custom ground_truth.json (optional)", type=["json"])
    pred_file = col_u2.file_uploader("Custom predictions.json (optional)", type=["json"])

    if gt_file and pred_file:
        try:
            active_gt = validate_records(json.loads(gt_file.read().decode("utf-8")), label="ground_truth.json")
            active_pred = validate_records(json.loads(pred_file.read().decode("utf-8")), label="predictions.json")
        except (json.JSONDecodeError, UnicodeDecodeError, RecordSchemaError) as exc:
            st.error(f"Invalid upload: {exc}")
            st.stop()
        build_label = "uploaded-build"
    else:
        build_choice = st.radio(
            "Simulated Build (injected bugs, not real OCR)",
            ["v1.0 (Buggy Baseline)", "v1.1 (Fixed Candidate)"],
            horizontal=True,
        )
        active_gt = gt_dicts
        active_pred = sim_v1 if build_choice.startswith("v1.0") else sim_v11
        build_label = "v1.0" if build_choice.startswith("v1.0") else "v1.1"

    report = evaluate_predictions(active_gt, active_pred, build_version=build_label)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Normalized Match", f"{report.normalized_match_rate * 100:.1f}%")
    m2.metric("Exact Match", f"{report.exact_match_rate * 100:.1f}%")
    m3.metric("Mean CER", f"{report.mean_cer:.4f}")
    m4.metric("Format Valid Rate", f"{report.format_valid_rate * 100:.1f}%")

    err_df = pd.DataFrame([{"error_type": k, "count": v} for k, v in report.error_breakdown.items()])
    field_df = pd.DataFrame([{"field_name": k, "accuracy": v} for k, v in report.per_field_accuracy.items()])
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(field_df, x="field_name", y="accuracy", title="Accuracy by Form Field"), width="stretch")
    c2.plotly_chart(px.bar(err_df, x="error_type", y="count", title="Error Taxonomy Breakdown"), width="stretch")

    detail_df = pd.DataFrame([vars(r) for r in report.field_results])
    st.dataframe(detail_df, width="stretch")
    st.download_button(
        "Download Field Report CSV",
        data=detail_df.to_csv(index=False).encode("utf-8"),
        file_name=f"qa_report_{build_label}.csv",
        mime="text/csv",
    )

with tab_diff:
    rep_base = evaluate_predictions(gt_dicts, sim_v1, build_version="v1.0")
    rep_cand = evaluate_predictions(gt_dicts, sim_v11, build_version="v1.1")
    diff = compare_builds(rep_base, rep_cand, min_accuracy=min_accuracy)

    d1, d2, d3, d4 = st.columns(4)
    d1.metric(
        "v1.0 -> v1.1 Accuracy",
        f"{diff['candidate_accuracy'] * 100:.1f}%",
        f"{diff['accuracy_delta_pp']:+.2f} pp",
    )
    d2.metric("Mean CER Delta", f"{diff['candidate_cer']:.4f}", f"{diff['cer_delta']:+.4f}")
    d3.metric("Improvements", diff["improvements_count"])
    d4.metric("Regressions", diff["regressions_count"])

    if diff["gate_passed"]:
        st.success(f"Release Gate PASSED (regressions=0, accuracy >= {min_accuracy * 100:.0f}%)")
    else:
        st.error("Release Gate FAILED: inspect regressions or accuracy shortfall below.")

    if diff["improvements"]:
        st.subheader("Fixed Issues (v1.0 -> v1.1)")
        st.dataframe(pd.DataFrame(diff["improvements"]), width="stretch")
    if diff["regressions"]:
        st.subheader("Regressions Detected")
        st.dataframe(pd.DataFrame(diff["regressions"]), width="stretch")
