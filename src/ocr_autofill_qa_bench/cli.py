"""CLI entrypoint for generating synthetic Thai gov-form suites and evaluating OCR/Autofill runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ocr_autofill_qa_bench.evaluator import RecordSchemaError, compare_builds, evaluate_predictions, validate_records
from ocr_autofill_qa_bench.generator import (
    cases_to_dicts,
    generate_synthetic_cases,
    render_form_png_bytes,
    simulate_team_ocr_autofill,
)


def _load_records(path: Path, label: str) -> list[dict[str, object]]:
    """Load and schema-check a ground-truth/predictions JSON file, exiting with a clear message on error."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        sys.exit(f"error: {label} file not found: {path}")
    except json.JSONDecodeError as exc:
        sys.exit(f"error: {label} file {path} is not valid JSON: {exc}")
    try:
        return validate_records(payload, label=f"{label} ({path})")
    except RecordSchemaError as exc:
        sys.exit(f"error: {exc}")


def main() -> None:
    """Execute qa-bench subcommands (generate, evaluate, demo)."""
    parser = argparse.ArgumentParser(description="Thai OCR & Autofill QA Regression Bench")
    sub = parser.add_subparsers(dest="command", required=True)

    gen_p = sub.add_parser("generate", help="Generate synthetic degraded form images + Ground Truth JSON.")
    gen_p.add_argument("--out", default="data/runs/synthetic", help="Output directory for PNGs and ground_truth.json")
    gen_p.add_argument("--count", type=int, default=8)
    gen_p.add_argument("--seed", type=int, default=42, help="RNG seed (same seed -> identical cases and PNGs)")
    gen_p.add_argument(
        "--preset",
        default="skewed_scan",
        choices=["clean", "skewed_scan", "low_dpi_blur", "shadow_watermark", "noisy_fax"],
    )

    eval_p = sub.add_parser("evaluate", help="Evaluate OCR/Autofill predictions JSON against Ground Truth JSON.")
    eval_p.add_argument("--gt", required=True, help="Path to ground_truth.json")
    eval_p.add_argument("--pred", required=True, help="Path to candidate predictions.json")
    eval_p.add_argument("--baseline", default=None, help="Optional baseline predictions.json for regression diff")
    eval_p.add_argument("--version", default="candidate")
    eval_p.add_argument("--min-accuracy", type=float, default=0.90)

    demo_p = sub.add_parser(
        "demo",
        help="Run the v1.0 vs v1.1 regression demo on SIMULATED predictions (hand-coded bug injection, not real OCR).",
    )
    demo_p.add_argument("--count", type=int, default=12)
    demo_p.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.command == "generate":
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        cases = generate_synthetic_cases(count=args.count, preset=args.preset, seed=args.seed)
        for case in cases:
            (out_dir / f"{case.case_id}.png").write_bytes(render_form_png_bytes(case))
        gt_path = out_dir / "ground_truth.json"
        gt_path.write_text(json.dumps(cases_to_dicts(cases), ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"generated_cases": len(cases), "output_dir": str(out_dir), "ground_truth": str(gt_path)}))
        return

    if args.command == "evaluate":
        gt = _load_records(Path(args.gt), "ground truth")
        pred = _load_records(Path(args.pred), "predictions")
        cand_report = evaluate_predictions(gt, pred, build_version=args.version)

        payload: dict[str, object] = {"candidate": cand_report.to_dict()}
        gate_ok = cand_report.normalized_match_rate >= args.min_accuracy
        if args.baseline:
            base_pred = _load_records(Path(args.baseline), "baseline predictions")
            base_report = evaluate_predictions(gt, base_pred, build_version="baseline")
            diff = compare_builds(base_report, cand_report, min_accuracy=args.min_accuracy)
            payload["regression_diff"] = diff
            gate_ok = bool(diff["gate_passed"])

        print(json.dumps(payload, ensure_ascii=False, indent=2))
        if not gate_ok:
            sys.exit(1)
        return

    if args.command == "demo":
        cases = generate_synthetic_cases(count=args.count, preset="skewed_scan", seed=args.seed)
        gt = cases_to_dicts(cases)
        pred_v1 = simulate_team_ocr_autofill(cases, build_version="v1.0")
        pred_v11 = simulate_team_ocr_autofill(cases, build_version="v1.1")
        rep_v1 = evaluate_predictions(gt, pred_v1, build_version="v1.0")
        rep_v11 = evaluate_predictions(gt, pred_v11, build_version="v1.1")
        diff = compare_builds(rep_v1, rep_v11, min_accuracy=0.95)
        print(
            json.dumps(
                {
                    "v1.0": {k: v for k, v in rep_v1.to_dict().items() if k != "field_results"},
                    "v1.1": {k: v for k, v in rep_v11.to_dict().items() if k != "field_results"},
                    "regression_diff": diff,
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
