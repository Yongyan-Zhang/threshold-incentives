import math
import unittest

from threshold_incentives.benchmarks import (
    minimum_payout_redundant_team,
    minimum_payout_three_player,
    minimum_payout_threshold_team,
    minimum_payout_two_player,
)
from threshold_incentives.model import ThresholdGame, evaluate_policy


class WelfareTests(unittest.TestCase):
    def test_two_player_witness(self):
        policy = evaluate_policy(ThresholdGame(2, (1, 1), (2, 2)), (1.25, 0), 0.02)
        self.assertAlmostEqual(policy.worst_welfare, 1.54)
        self.assertAlmostEqual(policy.dual_lower_bound, 1.54)
        for profile, mass in {"00": 0.08, "10": 0.10, "01": 0, "11": 0.82}.items():
            self.assertAlmostEqual(policy.outcome_probabilities[profile], mass)
        for actual, expected in zip(policy.deviation_gains, ((-1.87, 0.02), (-0.82, 0.02))):
            for gain, expected_gain in zip(actual, expected):
                self.assertAlmostEqual(gain, expected_gain)

    def test_three_player_backup(self):
        game = ThresholdGame(2, (1, 1, 1), (2, 2, 2))
        self.assertAlmostEqual(evaluate_policy(game, (1.25, 0, 0), 0).worst_welfare, 7 / 3)
        self.assertAlmostEqual(evaluate_policy(game, (1.25, 1.25, 0), 0.02).worst_welfare, 3.66)

    def test_individual_costs_and_benefits(self):
        game = ThresholdGame(1, (1, 2), (2, 5))
        self.assertAlmostEqual(evaluate_policy(game, (0, 0), 0).worst_welfare, 4)

    def test_invalid_policy(self):
        game = ThresholdGame(2, (1, 1), (2, 2))
        for bonuses, epsilon in [((1,), 0.02), ((-1, 0), 0.02), ((1, 0), -0.02)]:
            with self.subTest(bonuses=bonuses, epsilon=epsilon), self.assertRaises(ValueError):
                evaluate_policy(game, bonuses, epsilon)


class BenchmarksTests(unittest.TestCase):
    def test_two_player_recipient_switch(self):
        low = minimum_payout_two_player(1.50, 0.02, 1.90)
        high = minimum_payout_two_player(1.50, 0.06, 1.90)
        self.assertEqual(low.status, "verified")
        self.assertEqual(high.status, "verified")
        self.assertEqual(low.evaluation.bonuses[1], 0)
        self.assertAlmostEqual(low.evaluation.max_payout, 1.2272727272727273)
        self.assertAlmostEqual(high.evaluation.bonuses[1], 0.182678552)
        self.assertAlmostEqual(high.evaluation.max_payout, 1.8853571041)

    def test_three_player_high_target(self):
        design = minimum_payout_three_player(3.60, 0.02, 2.50)
        self.assertEqual(design.status, "verified")
        first, second, third = design.evaluation.bonuses
        self.assertAlmostEqual(design.evaluation.max_payout, 2.3928474534283026)
        self.assertAlmostEqual((first - 1) / (second - 1), math.sqrt(3))
        self.assertEqual(third, 0)

    def test_larger_team_with_variable_benefit(self):
        for players, benefit, target, payout in [
            (4, 2, 5.60, 2.1068585302),
            (3, 1.5, 2.30, 2.0918367347),
        ]:
            with self.subTest(players=players, benefit=benefit):
                design = minimum_payout_redundant_team(players, benefit, target, 0.004, 2.20)
                self.assertEqual(design.status, "verified")
                self.assertAlmostEqual(design.evaluation.max_payout, payout)
                self.assertAlmostEqual(design.evaluation.worst_welfare, target)

    def test_three_required_optimally_equal(self):
        design = minimum_payout_threshold_team(4, 3, 2, 4.60, 0.004, 3.30)
        self.assertEqual(design.status, "verified")
        self.assertAlmostEqual(design.evaluation.max_payout, 3.2727272727)
        first, second, third, fourth = design.evaluation.bonuses
        self.assertAlmostEqual(first, second)
        self.assertAlmostEqual(first, third)
        self.assertEqual(fourth, 0)
        self.assertAlmostEqual(design.evaluation.dual_lower_bound, 4.60)

    def test_domain_and_budget_are_distinct(self):
        self.assertEqual(minimum_payout_two_player(1.50, 0.06, 1.87).status, "infeasible")
        self.assertEqual(minimum_payout_two_player(1.50, 0, 1.9).status, "unsupported")
        self.assertEqual(
            minimum_payout_threshold_team(4, 3, 2, 4.6, 0.004, 3.2).status, "infeasible"
        )
        self.assertEqual(
            minimum_payout_threshold_team(4, 3, 2, 4.6, 0.004, 3.4).status, "unsupported"
        )


if __name__ == "__main__":
    unittest.main()
