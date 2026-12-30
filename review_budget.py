"""Audit review workloads from the combined forest's saved threshold counts."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

METRICS = Path(__file__).with_name("metrics.json")


@dataclass(frozen=True)
class Point:
    percent: int
    flagged: int
    flagged_errors: int
    kept: int
    kept_errors: int

    @property
    def flagged_correct(self):
        return self.flagged - self.flagged_errors

    @property
    def retained_accuracy(self):
        return 1 - self.kept_errors / self.kept if self.kept else None


def audit(data):
    n, correct = data["n"], data["correct"]
    if type(n) is not int or type(correct) is not int or not 0 <= correct <= n or not n:
        raise ValueError("Invalid validation totals")
    matrix = data["matrix"]
    if (
        len(matrix) != len(data["labels"])
        or any(len(row) != len(matrix) for row in matrix)
        or any(type(x) is not int or x < 0 for row in matrix for x in row)
        or sum(map(sum, matrix)) != n
        or sum(row[i] for i, row in enumerate(matrix)) != correct
    ):
        raise ValueError("Confusion matrix disagrees with validation totals")
    rows = data["thresholds"]
    if len(rows) != 101 or rows[0] != [n, correct]:
        raise ValueError("Expected 101 cutoffs beginning with all validation records")
    points = []
    previous_good, previous_bad = correct, n - correct
    for percent, pair in enumerate(rows):
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(x) is not int for x in pair)
        ):
            raise ValueError("Expected two integer counts at each cutoff")
        kept, good = pair
        bad = kept - good
        # Increasing the cutoff can only remove examples from each group.
        if not (0 <= good <= previous_good and 0 <= bad <= previous_bad):
            raise ValueError(f"Invalid retained counts at cutoff {percent / 100:.2f}")
        points.append(Point(percent, n - kept, n - correct - bad, kept, bad))
        previous_good, previous_bad = good, bad
    return points


def under_budget(points, capacity):
    """Maximize observed errors flagged, then minimize workload and cutoff."""
    if type(capacity) is not int or not 0 <= capacity <= points[0].kept:
        raise ValueError(f"Capacity must be an integer from 0 to {points[0].kept}")
    return min(
        (p for p in points if p.flagged <= capacity),
        key=lambda p: (-p.flagged_errors, p.flagged, p.percent),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capacity", type=int, default=490, help="Maximum records to flag"
    )
    args = parser.parse_args()
    points = audit(json.loads(METRICS.read_text(encoding="utf-8")))
    try:
        selected = under_budget(points, args.capacity)
    except ValueError as exc:
        parser.error(str(exc))
    print(
        "Retrospective comparison on the same validation folds. No review outcomes were measured."
    )
    for label, p in (("Original", points[40]), ("Within capacity", selected)):
        acc = p.retained_accuracy
        print(f"\n{label} | score below {p.percent / 100:.2f}")
        print(
            f"{p.flagged} flagged ({p.flagged_errors} errors, {p.flagged_correct} correct)"
        )
        print(f"{p.kept} retained ({p.kept_errors} errors)")
        print("Retained accuracy", "undefined" if acc is None else f"{acc:.2%}")
    print(f"\nUnused capacity with selected cutoff: {args.capacity - selected.flagged}")


if __name__ == "__main__":
    main()
