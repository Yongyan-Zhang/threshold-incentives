import json
import unittest
from fractions import Fraction

from experiments.positive_regret import (
    CASES,
    exact_policy,
    matched_allocations,
    redundancy_comparison,
)
from experiments.recipients import benefit_spread


class AllocationTests(unittest.TestCase):
    def test_positive_regret_optima(self):
        expected = {
            "regret_001": 1.27675328,
            "regret_010": 1.56128601,
            "regret_020": 1.72658608,
            "two_player_switch": 1.88535710,
            "three_required_two": 2.39284745,
            "four_required_two": 2.10685853,
            "four_required_three": 3.27272727,
            "heterogeneous": 2.07392595,
        }
        self.assertEqual({case.name for case in CASES}, set(expected))
        for case in CASES:
            with self.subTest(case=case.name):
                policy = exact_policy(case)
                self.assertAlmostEqual(policy.max_payout, expected[case.name])
                self.assertAlmostEqual(policy.worst_welfare, case.target)
                self.assertAlmostEqual(policy.dual_lower_bound, case.target)

    def test_spread_supplement_and_99_percent_control(self):
        for d, gap in [(0, "1/7"), (Fraction(1, 4), "1/28"), (Fraction(33, 100), "1/700")]:
            with self.subTest(d=d):
                row = benefit_spread(d)
                self.assertEqual(row["gap_exact"], gap)
                self.assertEqual(row["cce_fewest"], 2)
                self.assertLess(row["single_cce_A"], 2.5)
                self.assertLess(row["best_at_99pct"], 2.5)
                self.assertAlmostEqual(row["best_at_gap"], 2.5)
                self.assertAlmostEqual(row["payout"], 1.001 + float(Fraction(gap)))
                self.assertEqual(row["split_checks"], 66)

    def test_spread_endpoints(self):
        for d in (Fraction(1, 3), 1 / 3, 0.5, 0.99):
            row = benefit_spread(d)
            self.assertEqual((row["nash_fewest"], row["cce_fewest"]), (1, 1))
            self.assertAlmostEqual(row["single_cce_A"], 4 - 5 / (3 + float(d)))
            self.assertAlmostEqual(row["single_cce_B"], 7 / 3)
            self.assertAlmostEqual(row["single_cce_C"], 4 - 5 / (3 - float(d)))
            self.assertEqual(row["gap_exact"], "0")
            self.assertEqual(row["split_checks"], 0)
        for invalid in (-0.01, 1):
            with self.assertRaises(ValueError):
                benefit_spread(invalid)

    def test_three_allocations_at_the_same_payout(self):
        bonuses = [1.185760498046875, 0.3759002685546875, 0.0]
        b = sum(bonuses)
        rows = matched_allocations([dict(epsilon=0.01, upper=b, bonuses=json.dumps(bonuses))])
        self.assertEqual([r["meets_target"] for r in rows], [False, False, True])
        for r, welfare in zip(rows, [2.33617353, 2.49625429, 2.50053763]):
            self.assertAlmostEqual(sum(json.loads(r["bonuses"])), b)
            self.assertAlmostEqual(r["dual"], welfare)
        with self.assertRaises(RuntimeError):
            matched_allocations([dict(epsilon=0.01, upper=b + 0.1, bonuses=json.dumps(bonuses))])

    def test_size_comparison_target_rules(self):
        rows = redundancy_comparison()
        fixed = [r["min_payout"] for r in rows if r["target_rule"] == "fixed_loss_0.40"]
        share = [r["min_payout"] for r in rows if r["target_rule"] == "fraction_0.96"]
        self.assertEqual((len(fixed), len(share)), (4, 4))
        self.assertTrue(all(a < b for a, b in zip(fixed, fixed[1:])))
        self.assertTrue(all(a > b for a, b in zip(share, share[1:])))
        self.assertAlmostEqual(fixed[-1], share[-1])
        for row in rows:
            self.assertAlmostEqual(row["worst_welfare"], row["target"])


if __name__ == "__main__":
    unittest.main()
