"""Check the experiment selection and the public tables without retraining."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_ahns import GROCERY, parameters, plan, read_csv
from summarize_ahns import DEFAULT, paired_rows


class TestExperimentPlan(unittest.TestCase):
    def test_last_eight(self):
        jobs = [j for j in plan() if "eight" in j["suites"].split()]
        expected = [("ML_1M_LOO", "2024", method) for method in ("uniform", "softmax")]
        expected.extend((GROCERY, seed, method) for seed in ("2025", "2026")
                        for method in ("single", "uniform", "softmax"))
        self.assertCountEqual([(j["dataset"], j["seed"], j["method"]) for j in jobs], expected)
        for job in jobs:
            flags = parameters(job, 200)
            self.assertEqual(flags["beta"], "0.3" if job["dataset"] == GROCERY else "0.5")
            self.assertEqual(flags["ahns_k"], "1" if job["method"] == "single" else "3")
            weighting = "softmax" if job["method"] == "softmax" else "uniform"
            self.assertEqual(flags["ahns_weighting"], weighting)

    def test_released_results_match_plan(self):
        jobs = plan()
        results = read_csv(DEFAULT)
        self.assertEqual(len(jobs), 24)
        self.assertCountEqual([{k: r[k] for k in jobs[0]} for r in results], jobs)
        self.assertTrue(all(r["epoch_limit"] == "200" for r in results))
        self.assertEqual(len(paired_rows(results)), 9)

    def test_pairing_rejects_duplicates_missing_seeds_and_smoke_tests(self):
        rows = [r for r in read_csv(DEFAULT)
                if r["dataset"] == GROCERY and "ablation" in r["suites"].split()]
        for invalid in (rows + rows[:1], rows[1:], [dict(rows[0], epoch_limit="1"), *rows[1:]]):
            with self.assertRaises(ValueError):
                paired_rows(invalid)


if __name__ == "__main__":
    unittest.main()
