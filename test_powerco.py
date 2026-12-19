"""Checks for synthetic input, feature calculations and decision rules."""
import json
import unittest
import numpy as np
import pandas as pd

from run import analyse, policy, rank_flags
from simulate import features, simulate
from explore import SAMPLE, describe


class UtilityTests(unittest.TestCase):
    def setUp(self):
        self.customers, self.history = simulate(40)

    def test_reproducibility(self):
        again = simulate(40)
        pd.testing.assert_frame_equal(self.customers, again[0])
        pd.testing.assert_frame_equal(self.history, again[1])

    def test_annual_change_and_no_leakage(self):
        self.history.loc[self.history.account == 0, "cents_per_kwh"] = [10] * 11 + [12]
        x, y = features(self.customers, self.history.sample(frac=1, random_state=1))
        self.assertAlmostEqual(x.loc[0, "price_change"], .2)
        self.assertAlmostEqual(x.loc[0, "price_largest_rise"], .2)
        self.assertEqual(x.shape, (40, 9))
        self.assertTrue({"account", "churn"}.isdisjoint(x.columns))
        self.assertTrue(x.index.equals(y.index))

    def test_incomplete_or_repeated_month(self):
        for bad in [self.history.iloc[1:], pd.concat([self.history, self.history.iloc[:1]])]:
            with self.assertRaises(ValueError):
                features(self.customers, bad)

    def test_zero_tariff(self):
        self.history.loc[0, "cents_per_kwh"] = 0
        with self.assertRaises(ValueError):
            features(self.customers, self.history)

    def test_budget_and_ties(self):
        self.assertEqual(rank_flags([.1, .8, .8, .6], .25).tolist(),
                         [False, True, False, False])
        with self.assertRaises(ValueError):
            rank_flags([.2], 1.5)

    def test_metrics_and_empty_list(self):
        y = [1, 0, 1, 0, 0, 0]
        result = policy(y, [1, 1, 0, 0, 0, 0])
        self.assertEqual(result["lift"], 1.5)
        self.assertEqual(result["missed"], 1)
        self.assertIsNone(policy(y, np.zeros(6))["precision"])

    def test_holdout_accounting(self):
        report = analyse(1200, 10)
        self.assertEqual(report["test"] + report["train"], 1200)
        for pct, row in report["budgets"].items():
            self.assertEqual(row["contacts"], 3 * int(pct))
            self.assertEqual(row["caught"] + row["missed"], report["departures"])
        self.assertEqual(report["budgets"]["100"]["lift"], 1.0)

    def test_published_scenarios(self):
        report = json.loads(SAMPLE.read_text(encoding="utf-8"))
        self.assertEqual(report["departures"], 207)
        self.assertEqual(len(report["budgets"]), 100)
        for pct, caught in [(5, 45), (10, 67), (20, 105)]:
            row = report["budgets"][str(pct)]
            self.assertEqual(row["caught"], caught)
            self.assertIn(f"{pct}% ({pct * 30} accounts)", describe(report, pct))
