"""
CSV I/O utilities for loading claims, user history, evidence requirements,
and writing the final output.
"""

import csv
from pathlib import Path
from typing import Dict, List

from config import (
    CLAIMS_CSV, SAMPLE_CLAIMS_CSV, USER_HISTORY_CSV,
    EVIDENCE_REQ_CSV, OUTPUT_COLUMNS,
)


def load_claims(csv_path: Path = None) -> List[Dict]:
    """Load claims from CSV file."""
    if csv_path is None:
        csv_path = CLAIMS_CSV
    rows = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Clean up any \r in values
            cleaned = {k.strip(): v.strip() if v else "" for k, v in row.items()}
            rows.append(cleaned)
    print(f"  Loaded {len(rows)} claims from {csv_path.name}")
    return rows


def load_user_history(csv_path: Path = None) -> Dict[str, Dict]:
    """Load user history indexed by user_id."""
    if csv_path is None:
        csv_path = USER_HISTORY_CSV
    history = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {k.strip(): v.strip() if v else "" for k, v in row.items()}
            uid = cleaned.get("user_id", "")
            if uid:
                history[uid] = cleaned
    print(f"  Loaded history for {len(history)} users")
    return history


def load_evidence_requirements(csv_path: Path = None) -> List[Dict]:
    """Load evidence requirements."""
    if csv_path is None:
        csv_path = EVIDENCE_REQ_CSV
    reqs = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {k.strip(): v.strip() if v else "" for k, v in row.items()}
            reqs.append(cleaned)
    print(f"  Loaded {len(reqs)} evidence requirements")
    return reqs


def load_sample_claims_with_labels() -> List[Dict]:
    """Load sample claims with ground truth labels for evaluation."""
    return load_claims(SAMPLE_CLAIMS_CSV)


def write_output(results: List[Dict], output_path: Path) -> None:
    """Write results to output CSV in the required column order."""
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL,
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in results:
            writer.writerow(row)
    print(f"  Wrote {len(results)} rows to {output_path}")
