import unittest
from fractions import Fraction
from itertools import product

from experiments.benefit_sensitivity import BENEFITS, design_policy, loss_grid
from threshold_incentives.model import ThresholdGame, evaluate_policy
from threshold_incentives.zero_regret import budget_comparison, welfare_floors_when_first_works


class CommonBenefitTests(unittest.TestCase):
    def test_grid_and_exact_budget_breakpoints(self):
        hundredths = {Fraction(i, 100) for i in range(10, 201)}
        for v in BENEFITS:
            maximum = 3 * v - 2
            peak_gap = (v - 1) ** 2 / (2 * v**2 - v + 1)
            cases = {
                1 - 1 / v: (2, 2),
                Fraction(1): (1.5, 1.5),
                1 + 1 / v: (1, 1 + peak_gap),
                (3 * v - 1) / (2 * v - 1): (1, 1),
            }
            self.assertEqual(set(loss_grid(v)), hundredths.union(cases))
            for loss, (nash, cce) in cases.items():
                with self.subTest(v=v, loss=loss):
                    comparison = budget_comparison(maximum - loss, v)
                    self.assertEqual(comparison.nash_payout_infimum, float(nash))
                    self.assertEqual(comparison.cce_payout_infimum, float(cce))

    def test_peak_and_fixed_loss_trends(self):
        peaks = [Fraction(x) for x in ("1/7", "9/44", "1/4", "25/88", "9/29")]
        fixed = [Fraction(x) for x in ("1/7", "2/17", "1/10", "2/23", "1/13")]
        for v, peak_gap, fixed_gap in zip(BENEFITS, peaks, fixed):
            maximum = 3 * v - 2
            gaps = {
                loss: budget_comparison(maximum - loss, v).extra_payout for loss in loss_grid(v)
            }
            peak = max(gaps, key=gaps.get)
            self.assertEqual(peak, 1 + 1 / v)
            self.assertAlmostEqual(gaps[peak], float(peak_gap))
            self.assertAlmostEqual(gaps[Fraction(3, 2)], float(fixed_gap))
            for loss, gap in gaps.items():
                self.assertEqual(gap > 0, 1 < loss < (3 * v - 1) / (2 * v - 1))

    def test_mixed_nash_floor_and_cce_lp_for_split_bonuses(self):
        for v, b, c in product(BENEFITS, (0, 0.2, 0.95), (0, 0.4, 0.85)):
            with self.subTest(v=v, b=b, c=c):
                game = ThresholdGame(2, (1,) * 3, (v,) * 3)
                # Each backup's idle probability makes the other indifferent.
                idle_b, idle_c = (1 - c) / v, (1 - b) / v
                p = [
                    idle_b * idle_c,
                    (1 - idle_b) * idle_c,
                    idle_b * (1 - idle_c),
                    (1 - idle_b) * (1 - idle_c),
                ]
                mixed = sum(prob * w for prob, w in zip(p, (-1, 3 * v - 2, 3 * v - 2, 3 * v - 3)))
                nash, cce = welfare_floors_when_first_works(b, c, v)
                self.assertAlmostEqual(nash, mixed)
                policy = evaluate_policy(game, (1.001, b, c), 0)
                self.assertAlmostEqual(cce, policy.worst_welfare)
                if b + c < 1:
                    best_nash, best_cce = welfare_floors_when_first_works(b + c, 0, v)
                    self.assertGreaterEqual(best_nash + 1e-10, nash)
                    self.assertGreaterEqual(best_cce + 1e-10, cce)

    def test_recipient_switch_and_witness(self):
        for v in BENEFITS:
            game = ThresholdGame(2, (1,) * 3, (v,) * 3)
            one = design_policy(game, 1)
            self.assertAlmostEqual(one["lp_failure_probability"], 1 / (2 * v - 1))
            self.assertAlmostEqual(one["lp_excess_effort_probability"], 0)
            for loss in loss_grid(v):
                comparison = budget_comparison(3 * v - 2 - loss, v)
                extra_recipient = (
                    comparison.nash_payout_infimum == 1 < comparison.cce_payout_infimum
                )
                self.assertEqual(extra_recipient, 1 + 1 / v <= loss < (3 * v - 1) / (2 * v - 1))
            peak = budget_comparison(3 * v - 3 - 1 / v, v)
            robust = design_policy(game, peak.cce_payout_infimum)
            self.assertEqual((one["recipients"], robust["recipients"]), (1, 2))
            self.assertAlmostEqual(one["payout"], 1.001)
            self.assertAlmostEqual(robust["payout"], peak.cce_payout_infimum + 0.001)
            self.assertAlmostEqual(robust["lp_cce_lower_bound"], peak.target)
            full = design_policy(game, 2)
            self.assertAlmostEqual(full["payout"], 2.002)
            self.assertAlmostEqual(full["lp_cce_welfare"], 3 * v - 2)

    def test_domain_and_inactive_failure_branch(self):
        for v in (1.9, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                budget_comparison(1, v)
            with self.assertRaises(ValueError):
                welfare_floors_when_first_works(0, 0, v)
        for target in (0, 10.01, float("nan")):
            with self.assertRaises(ValueError):
                budget_comparison(target, 4)
        for loss in (Fraction(11, 3), 9):  # Zero or negative formal inverse denominator.
            self.assertEqual(budget_comparison(10 - loss, 4).cce_payout_infimum, 1)
        self.assertEqual(budget_comparison(10, 4).cce_payout_infimum, 2)

    def test_all_three_required_strict_threshold(self):
        game = ThresholdGame(3, (1,) * 3, (2,) * 3)
        for bonuses in ((1, 1, 0), (1.001, 1, 0)):
            self.assertLessEqual(evaluate_policy(game, bonuses, 0).worst_welfare, 0)
        checked = evaluate_policy(game, (1.001, 1.001, 0), 0)
        self.assertAlmostEqual(checked.dual_lower_bound, 3)
        self.assertAlmostEqual(checked.outcome_probabilities["111"], 1)


if __name__ == "__main__":
    unittest.main()
