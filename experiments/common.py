import csv
from pathlib import Path

TOL = 1e-8
EFFORT_MARGIN = 0.001
TARGET = 2.5


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def policy_near_infimum(payout_infimum: float) -> tuple[float, float, float]:
    """Add a small margin wherever a bonus must strictly exceed the unit cost."""
    if payout_infimum == 2:
        return 1 + EFFORT_MARGIN, 1 + EFFORT_MARGIN, 0.0
    return 1 + EFFORT_MARGIN, payout_infimum - 1, 0.0
