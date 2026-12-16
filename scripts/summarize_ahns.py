"""Print the paired Grocery comparisons from the full AHNS results (standard library only)."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev


DEFAULT = Path(__file__).resolve().parents[1] / "docs/results/ahns_results.csv"
METHODS = ("single", "uniform", "softmax")
METRICS = ("HR@5", "NDCG@5", "HR@10", "NDCG@10")
SEEDS = (2024, 2025, 2026)


def paired_rows(rows):
    scores = {}
    for row in rows:
        if row["dataset"] != "Grocery_and_Gourmet_Food" or "ablation" not in row["suites"].split():
            continue
        key = (int(row["seed"]), row["method"])
        if key in scores or row["beta"] != "0.3" or row["epoch_limit"] != "200":
            raise ValueError(f"Unexpected configuration or duplicate run: {row['tag']}")
        # Test scores are logged to four decimal places. Pair exact integer units.
        scores[key] = {m: round(float(row["test_" + m]) * 10000) for m in METRICS}
    expected = {(s, m) for s in SEEDS for m in METHODS}
    if scores.keys() != expected:
        raise ValueError(f"Need the full Grocery ablation. Check: {scores.keys() ^ expected}")
    return scores


def report(scores):
    for metric in METRICS:
        print(f"\nGrocery test {metric}    2024     2025     2026     mean     sample SD")
        for method in METHODS:
            values = [scores[s, method][metric] / 10000 for s in SEEDS]
            print(f"{method:23}", *(f"{x:.4f}  " for x in values),
                  f"{mean(values):.6f}   {stdev(values):.6f}")
        if metric.endswith("@10"):
            for a, b in (("uniform", "single"), ("softmax", "single"), ("softmax", "uniform")):
                delta = [(scores[s, a][metric] - scores[s, b][metric]) / 10000 for s in SEEDS]
                print(f"{a} - {b}:", *(f"{x:+.4f}" for x in delta),
                      f"mean={mean(delta):+.6f}, 2025-26={mean(delta[1:]):+.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, default=DEFAULT, nargs="?")
    with parser.parse_args().csv.open(encoding="utf-8-sig", newline="") as file:
        report(paired_rows(csv.DictReader(file)))
