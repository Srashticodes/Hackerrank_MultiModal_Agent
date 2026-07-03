"""
Evaluation Script — Runs the pipeline on sample_claims.csv and
compares predictions against ground truth labels.

Usage:
    python evaluation/main.py                    # Full pipeline eval
    python evaluation/main.py --predictions X    # Evaluate existing output
"""

import sys
import os
import csv
import argparse
import asyncio
from pathlib import Path
from collections import defaultdict

# Ensure code/ is on the Python path
CODE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(CODE_DIR))

import config


# ── Metric helpers ────────────────────────────────────────────

def accuracy(preds, truths):
    """Simple accuracy between two lists of values."""
    if not preds:
        return 0.0
    correct = sum(1 for p, t in zip(preds, truths) if p.strip().lower() == t.strip().lower())
    return correct / len(preds)


def set_f1(pred_str, truth_str):
    """F1 score between two semicolon-separated flag sets."""
    pred_set = set(f.strip().lower() for f in pred_str.split(";") if f.strip())
    truth_set = set(f.strip().lower() for f in truth_str.split(";") if f.strip())
    if not pred_set and not truth_set:
        return 1.0
    if not pred_set or not truth_set:
        return 0.0
    tp = len(pred_set & truth_set)
    precision = tp / len(pred_set) if pred_set else 0
    recall = tp / len(truth_set) if truth_set else 0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate_predictions(predictions, ground_truth):
    """
    Compare prediction rows against ground truth rows.
    Returns a detailed metrics dictionary.
    """
    # Index ground truth by (user_id, image_paths) for matching
    gt_index = {}
    for row in ground_truth:
        key = (row.get("user_id", ""), row.get("image_paths", ""))
        gt_index[key] = row

    # Match predictions to ground truth
    matched = []
    unmatched_preds = []
    for pred in predictions:
        key = (pred.get("user_id", ""), pred.get("image_paths", ""))
        gt = gt_index.get(key)
        if gt:
            matched.append((pred, gt))
        else:
            unmatched_preds.append(pred)

    if not matched:
        print("  WARNING: No predictions matched ground truth rows!")
        return {}

    # Compute per-field metrics
    fields = [
        "claim_status", "issue_type", "object_part",
        "evidence_standard_met", "valid_image", "severity",
    ]

    metrics = {"total_samples": len(ground_truth), "matched": len(matched)}

    for field in fields:
        preds = [p.get(field, "") for p, _ in matched]
        truths = [g.get(field, "") for _, g in matched]
        acc = accuracy(preds, truths)
        metrics[f"{field}_accuracy"] = acc

    # Risk flags F1
    f1_scores = []
    for pred, gt in matched:
        f1 = set_f1(pred.get("risk_flags", "none"), gt.get("risk_flags", "none"))
        f1_scores.append(f1)
    metrics["risk_flags_f1"] = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0

    # Supporting image IDs F1
    img_f1_scores = []
    for pred, gt in matched:
        f1 = set_f1(
            pred.get("supporting_image_ids", "none"),
            gt.get("supporting_image_ids", "none"),
        )
        img_f1_scores.append(f1)
    metrics["supporting_image_ids_f1"] = (
        sum(img_f1_scores) / len(img_f1_scores) if img_f1_scores else 0.0
    )

    # Per-case breakdown
    metrics["per_case"] = []
    for pred, gt in matched:
        case = {
            "user_id": pred.get("user_id"),
            "claim_status_match": pred.get("claim_status", "").lower() == gt.get("claim_status", "").lower(),
            "issue_type_match": pred.get("issue_type", "").lower() == gt.get("issue_type", "").lower(),
            "object_part_match": pred.get("object_part", "").lower() == gt.get("object_part", "").lower(),
            "pred_status": pred.get("claim_status"),
            "true_status": gt.get("claim_status"),
            "pred_issue": pred.get("issue_type"),
            "true_issue": gt.get("issue_type"),
        }
        metrics["per_case"].append(case)

    return metrics


def print_report(metrics):
    """Pretty-print the evaluation report."""
    print("\n" + "=" * 65)
    print("  EVALUATION REPORT")
    print("=" * 65)

    print(f"\n  Samples: {metrics.get('total_samples', 0)}  |  Matched: {metrics.get('matched', 0)}")
    print(f"\n  {'Metric':<35} {'Score':>10}")
    print(f"  {'-'*35} {'-'*10}")

    field_metrics = [
        ("claim_status_accuracy", "Claim Status Accuracy"),
        ("issue_type_accuracy", "Issue Type Accuracy"),
        ("object_part_accuracy", "Object Part Accuracy"),
        ("evidence_standard_met_accuracy", "Evidence Standard Met Accuracy"),
        ("valid_image_accuracy", "Valid Image Accuracy"),
        ("severity_accuracy", "Severity Accuracy"),
        ("risk_flags_f1", "Risk Flags F1"),
        ("supporting_image_ids_f1", "Supporting Image IDs F1"),
    ]

    for key, label in field_metrics:
        val = metrics.get(key, 0)
        bar = "#" * int(val * 20) + "-" * (20 - int(val * 20))
        print(f"  {label:<35} {val:>6.1%}  [{bar}]")

    # Per-case breakdown
    print(f"\n  {'Case':<12} {'Status':^10} {'Issue':^10} {'Part':^10} {'Pred Status':<20} {'True Status':<20}")
    print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*20} {'-'*20}")
    for case in metrics.get("per_case", []):
        s = "Y" if case["claim_status_match"] else "N"
        i = "Y" if case["issue_type_match"] else "N"
        p = "Y" if case["object_part_match"] else "N"
        print(f"  {case['user_id']:<12} {s:^10} {i:^10} {p:^10} {case['pred_status']:<20} {case['true_status']:<20}")

    print("\n" + "=" * 65 + "\n")



def load_csv(path):
    """Load CSV file as list of dicts."""
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {k.strip(): v.strip() if v else "" for k, v in row.items()}
            rows.append(cleaned)
    return rows


async def run_full_eval():
    """Run the pipeline on sample data and evaluate."""
    from main import run_pipeline

    sample_csv = config.SAMPLE_CLAIMS_CSV
    eval_output = CODE_DIR / "evaluation" / "sample_output.csv"

    print("Running pipeline on sample_claims.csv...")
    stats = await run_pipeline(sample_csv, eval_output)

    # Load predictions and ground truth
    predictions = load_csv(eval_output)
    ground_truth = load_csv(sample_csv)

    metrics = evaluate_predictions(predictions, ground_truth)
    print_report(metrics)

    return metrics, stats


def eval_existing(pred_path):
    """Evaluate an existing predictions file against sample ground truth."""
    predictions = load_csv(pred_path)
    ground_truth = load_csv(config.SAMPLE_CLAIMS_CSV)

    metrics = evaluate_predictions(predictions, ground_truth)
    print_report(metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate Evidence Review Pipeline")
    parser.add_argument(
        "--predictions", type=str, default=None,
        help="Path to existing predictions CSV to evaluate",
    )
    args = parser.parse_args()

    if args.predictions:
        eval_existing(args.predictions)
    else:
        asyncio.run(run_full_eval())


if __name__ == "__main__":
    main()
