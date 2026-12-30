import csv
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from trueodds import Anchored, check  # noqa: E402
import report  # noqa: E402
import shift  # noqa: E402


def cases(n, twist, seed=0):
    """Odds where the truth is sigmoid(twist * log odds)."""
    rng = np.random.default_rng(seed)
    odds = rng.normal(0, 2, n)
    return 1 / (1 + np.exp(-odds)), (rng.random(n) < 1 / (1 + np.exp(-twist * odds))).astype(int)


class AnchoredTests(unittest.TestCase):
    def test_good_odds_barely_move(self):
        ask = np.linspace(0.02, 0.98, 25)
        moves = [np.abs(Anchored().fit(*cases(100, 1, s)).predict(ask) - ask).mean() for s in range(20)]
        self.assertLess(np.mean(moves), 0.02)

    def test_bad_odds_are_fixed_with_enough_cases(self):
        p, y = cases(20_000, 0.4)
        fixed = Anchored().fit(p, y).predict(np.array([0.1, 0.5, 0.9]))
        truth = 1 / (1 + np.exp(-0.4 * np.log(np.array([0.1, 0.5, 0.9]) / np.array([0.9, 0.5, 0.1]))))
        np.testing.assert_allclose(fixed, truth, atol=0.02)

    def test_the_check_tells_bad_odds_from_good(self):
        self.assertEqual(check(*cases(1000, 0.4))["advice"], "adjust")
        self.assertNotEqual(check(*cases(1000, 1))["advice"], "adjust")
        with self.assertRaises(ValueError):
            check([0.5] * 60, [1] + [0] * 59)

    def test_many_classes_and_a_class_never_seen(self):
        rng = np.random.default_rng(1)
        p = rng.dirichlet(np.ones(5), 200)
        y = np.array([rng.choice(5, p=row) for row in p])
        p, y = p[y < 4], y[y < 4]
        out = Anchored().fit(p, y).predict(p)
        np.testing.assert_allclose(out.sum(1), 1)
        self.assertTrue(np.all(out > 0))

    def test_certain_odds_and_one_outcome_stay_finite(self):
        out = Anchored().fit([0, 1, 0.5, 0.2], [0, 0, 0, 0]).predict([0, 0.5, 1])
        self.assertTrue(np.all(np.isfinite(out)) and out.min() >= 0 and out.max() <= 1)

    def test_bad_input_is_refused(self):
        for p, y in (([0.5, 1.2], [0, 1]), ([0.5, np.nan], [0, 1]), ([0.5], [0, 1]), ([0.5, 0.5], [0, 2]),
                     ([[0.5, 0.1], [0.5, 0.5]], [0, 1])):
            with self.assertRaises(ValueError):
                Anchored().fit(p, y)


class BenchTests(unittest.TestCase):
    def test_no_dataset_family_is_on_both_sides(self):
        with open(ROOT / "bench/split.csv") as handle:
            rows = list(csv.DictReader(handle))
        sides = {s: {r["family"] for r in rows if r["split"] == s} for s in ("dev", "final")}
        self.assertEqual((len(sides["dev"]), len(sides["final"])), (24, 67))
        self.assertFalse(sides["dev"] & sides["final"])
        self.assertTrue(all(r["split"] == "final" for r in rows if not r["source"].startswith("tabrepo")))

    def test_late_outcomes_are_dropped(self):
        # Fresh labels are used from month 44, here 2021-09.
        self.assertTrue(shift.known_in_time({"outcome_date": "2021-08-31T00:00:00"}, "fresh", "2018-01"))
        self.assertFalse(shift.known_in_time({"outcome_date": "2021-09-01T00:00:00"}, "fresh", "2018-01"))
        self.assertTrue(shift.known_in_time({"outcome_date": "2023-01-01T00:00:00"}, "test", "2018-01"))

    def test_each_family_counts_once(self):
        rows = [dict(method=m, family=f, dataset=d, model="a", size=100, v=v)
                for m, f, d, v in (("x", "a", "a1", 0), ("x", "a", "a2", 2), ("x", "b", "b1", 5))]
        table = report.by_family(rows, lambda r: r["v"])
        self.assertEqual(table["x"], {"a": 1.0, "b": 5.0})
