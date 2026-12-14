import unittest

from threshold_incentives.model import evaluate_policy
from threshold_incentives.zero_regret import (
    THREE_PLAYER_GAME,
    budget_comparison,
    welfare_floors_when_first_works,
)


class ThreePlayerComparisonTests(unittest.TestCase):
    def test_budget_curve_breakpoints(self):
        for target, nash, cce in [
            (7 / 3, 1, 1),
            (2.5, 1, 8 / 7),
            (2.75, 1.25, 4 / 3),
            (3, 1.5, 1.5),
            (3.4, 1.9, 1.9),
            (4, 2, 2),
        ]:
            with self.subTest(target=target):
                comparison = budget_comparison(target)
                self.assertAlmostEqual(comparison.nash_payout_infimum, nash)
                self.assertAlmostEqual(comparison.cce_payout_infimum, cce)

    def test_target_domain(self):
        for target in (0, 4.01, float("nan")):
            with self.subTest(target=target), self.assertRaises(ValueError):
                budget_comparison(target)

    def test_single_bonus_has_correlated_failure_witness(self):
        nash, cce = welfare_floors_when_first_works(0, 0)
        self.assertAlmostEqual(nash, 2.5)
        self.assertAlmostEqual(cce, 7 / 3)
        policy = evaluate_policy(THREE_PLAYER_GAME, (1.001, 0, 0), 0)
        for profile in ("100", "110", "101"):
            self.assertAlmostEqual(policy.outcome_probabilities[profile], 1 / 3)

    def test_supplementary_bonus_reaches_target(self):
        for supplementary, expected in [(0, 7 / 3), (1 / 7, 2.5), (0.5, 3), (0.9, 3.4)]:
            with self.subTest(bonus=supplementary):
                _, cce = welfare_floors_when_first_works(supplementary, 0)
                self.assertAlmostEqual(cce, expected)
                policy = evaluate_policy(THREE_PLAYER_GAME, (1.001, supplementary, 0), 0)
                self.assertAlmostEqual(policy.dual_lower_bound, expected)


if __name__ == "__main__":
    unittest.main()
