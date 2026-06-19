"""Main inference entry point.

Usage:
    python -m code.main

Reads dataset/claims.csv, runs each row through the agent, and writes
output.csv at the repository root.
"""

import csv
from pathlib import Path

from .agent import process_claim
from .utils import log_entry
from .config import DATASET_DIR, OUTPUT_CSV

# Required output column order per problem_statement.md
FIELDNAMES = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]


def main():
    """Run inference on the full claims dataset and write results to output.csv."""
    claims_file = DATASET_DIR / "claims.csv"
    if not claims_file.is_file():
        raise FileNotFoundError(f"Claims file not found: {claims_file}")

    with claims_file.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    results = []
    for i, row in enumerate(rows, 1):
        try:
            result = process_claim(row, DATASET_DIR)
            results.append(result)
            if i % 10 == 0:
                log_entry(f"[INFO] Processed {i}/{len(rows)} claims")
        except Exception as exc:
            log_entry(
                f"[ERROR] Failed processing row {i} "
                f"user_id={row.get('user_id')}: {exc}"
            )

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for res in results:
            writer.writerow(res)

    log_entry(
        f"[INFO] Completed processing {len(results)}/{len(rows)} claims. "
        f"Output written to {OUTPUT_CSV}"
    )


if __name__ == "__main__":
    main()
