import unittest

from threshold_incentives.model import ThresholdGame, evaluate_policy
from threshold_incentives.solver import solve_design


class GeneralDesignTests(unittest.TestCase):
    def check_incumbent(self, game, result):
        self.assertIsNotNone(result.evaluation)
        checked = evaluate_policy(game, result.evaluation.bonuses, result.epsilon)
        self.assertLessEqual(checked.max_payout, result.budget)
        self.assertGreaterEqual(checked.dual_lower_bound, result.target)
        self.assertAlmostEqual(checked.worst_welfare, result.evaluation.worst_welfare)
        self.assertAlmostEqual(result.optimality_gap, checked.max_payout - result.lower_bound)
        return checked.max_payout

    def test_two_player_benchmark(self):
        game = ThresholdGame(2, (1, 1), (2, 2))
        expected = 1.88535710409625
        result = solve_design(game, 1.50, 0.06, 1.90, gap_tolerance=0.01, max_nodes=2000)
        payout = self.check_incumbent(game, result)
        self.assertEqual(result.status, "optimal_within_tolerance")
        self.assertLessEqual(result.optimality_gap, 0.01)
        self.assertLessEqual(result.lower_bound, expected + 1e-8)
        self.assertGreaterEqual(payout, expected - 1e-8)

    def test_heterogeneous_policy(self):
        game = ThresholdGame(2, (0.82, 1, 1.18), (1.6, 2, 2.4))
        result = solve_design(game, 3.85, 0.01, 2.30, gap_tolerance=0.01, max_nodes=3000)
        payout = self.check_incumbent(game, result)
        self.assertLessEqual(payout, 2.15 + 1e-8)
        self.assertEqual(result.status, "optimal_within_tolerance")

    def test_two_bonuses_require_distinct_regret_constraints(self):
        game = ThresholdGame(2, (1, 1, 1), (2, 2, 2))
        expected = 2.3928474534283026
        result = solve_design(game, 3.60, 0.02, 2.5, gap_tolerance=0.01, max_nodes=2000)
        payout = self.check_incumbent(game, result)
        self.assertEqual(result.status, "optimal_within_tolerance")
        self.assertLessEqual(result.lower_bound, expected + 1e-8)
        self.assertGreaterEqual(payout, expected - 1e-8)

    def test_threshold_three_benchmark(self):
        game = ThresholdGame(3, (1, 1, 1, 1), (2, 2, 2, 2))
        optimum = 3.272727272727273
        result = solve_design(game, 4.60, 0.004, 3.30, gap_tolerance=0.01, max_nodes=2000)
        payout = self.check_incumbent(game, result)
        self.assertEqual(result.status, "optimal_within_tolerance")
        self.assertLessEqual(result.lower_bound, optimum + 1e-8)
        self.assertGreaterEqual(payout, optimum - 1e-8)

    def test_exhausting_node_limit_preserves_pending_bound(self):
        game = ThresholdGame(2, (1, 1), (2, 2))
        optimum = 1.88535710409625
        result = solve_design(game, 1.50, 0.06, 1.90, gap_tolerance=0.0001, max_nodes=1)
        payout = self.check_incumbent(game, result)
        self.assertEqual(result.status, "search_limit")
        self.assertEqual(result.nodes_explored, 1)
        self.assertLessEqual(result.lower_bound, optimum)
        self.assertGreaterEqual(payout, optimum)
        self.assertGreater(result.optimality_gap, 0.0001)

    def test_payout_cap_infeasibility_requires_relaxation(self):
        game = ThresholdGame(1, (1,), (2,))
        # A single worker needs b >= 1.5 for 1 - .25/(1+b) >= .9.
        interrupted = solve_design(game, 0.9, 0.25, 1.0, max_nodes=0)
        self.assertEqual(interrupted.status, "search_limit")
        self.assertEqual(interrupted.lower_bound, 0.0)
        self.assertIsNone(interrupted.evaluation)
        result = solve_design(game, 0.9, 0.25, 1.0)
        self.assertEqual(result.status, "infeasible")
        self.assertGreater(result.nodes_explored, 0)
        self.assertIsNone(result.evaluation)

    def test_welfare_endpoints_and_regret_validation(self):
        game = ThresholdGame(1, (1,), (2,))
        zero = solve_design(game, 0.75, 0.25, 0)
        self.assertEqual(zero.status, "optimal_within_tolerance")
        self.assertEqual(self.check_incumbent(game, zero), 0)
        for target in (1.0, 1.01):
            impossible = solve_design(game, target, 0.001, 100)
            self.assertEqual(impossible.status, "infeasible")
            self.assertIsNone(impossible.evaluation)
        with self.assertRaisesRegex(ValueError, "epsilon"):
            solve_design(game, 0.75, 0, 1)


if __name__ == "__main__":
    unittest.main()
