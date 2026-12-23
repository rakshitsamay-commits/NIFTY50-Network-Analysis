"""Recalculate stable edge counts from individual pair frequencies."""
import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    summary = json.loads((RESULTS / "part_b_summary.json").read_text())
    check((summary["p"], summary["n_samples"]) == (50, 248), "Unexpected data dimensions")
    check(summary["stability_repetitions"] == 100, "Unexpected repetition count")
    names = set(summary["stocks"])
    check(len(names) == 50, "Expected 50 tickers")
    methods = ("Graphical Lasso", "Neighbourhood selection (OR)")
    pairs = {method: {} for method in methods}
    with (RESULTS / "part_b_edge_stability.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            method = row["estimator"]
            edge = tuple(sorted((row["stock_i"], row["stock_j"])))
            freq = float(row["frequency"])
            check(set(edge) <= names and edge[0] != edge[1], "Invalid edge")
            check(0 <= freq <= 1 and edge not in pairs[method], "Invalid or duplicate observation")
            check(str(freq >= 0.8) == row["stable_80pct"], "Stability flag mismatch")
            pairs[method][edge] = freq
    check(all(len(p) == 1225 for p in pairs.values()), "Missing stock pairs")
    a, b = ({e for e, f in pairs[m].items() if f >= 0.8} for m in methods)
    counts = len(a), len(b), len(a & b)
    check(counts == (125, 79, 78), f"Reference edge counts changed: {counts}")
    check(summary["stable_edge_overlap"]["common"] == counts[2], "Inconsistent summary")
    fit = json.loads((RESULTS / "custom_lasso_nodewise_validation.json").read_text())
    check(fit["custom_nonzero"] == fit["sklearn_nonzero"] == 7, "Lasso support mismatch")
    check(fit["max_abs_coefficient_difference"] < 1e-6, "Solver mismatch")
    print("Verified 1,225 pairs per estimator, 78 common stable edges and the Lasso regression.")


if __name__ == "__main__":
    main()
