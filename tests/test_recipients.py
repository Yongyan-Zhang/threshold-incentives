import math
import unittest
from fractions import Fraction

from experiments.recipients import normalized_targets, worker_comparisons
from threshold_incentives.model import ThresholdGame, evaluate_policy
from threshold_incentives.recipients import recipient_floors, volunteer_nash_floor


class RecipientTests(unittest.TestCase):
    def test_endpoints_include_exact_guarantees(self):
        f = recipient_floors(3, 2, 2)
        self.assertEqual((f.cce, f.nash), (7 / 3, 5 / 2))
        self.assertEqual(f.counts(7 / 3), (1, 1))
        self.assertEqual(f.counts(math.nextafter(f.cce, math.inf)), (1, 2))
        self.assertEqual(f.counts(2.5), (1, 2))
        self.assertEqual(f.counts(math.nextafter(f.nash, math.inf)), (2, 2))
        self.assertEqual(f.counts(4), (2, 2))
        self.assertEqual(recipient_floors(3, 2, 2.5).counts(Fraction(41, 10)), (1, 2))

    def test_equal_commitment_and_effort_margin(self):
        g = ThresholdGame(2, (1,) * 3, (2,) * 3)
        payout = 1.001 + 1 / 7
        for policy, nash, cce in (
            ((payout, 0, 0), 2.5, 7 / 3),
            ((1.001, 1 / 14, 1 / 14), 1033 / 392, 107 / 43),
            ((1.001, 1 / 7, 0), 37 / 14, 2.5),
        ):
            with self.subTest(policy=policy):
                self.assertAlmostEqual(sum(policy), payout)
                self.assertAlmostEqual(volunteer_nash_floor(g, policy), nash)
                self.assertAlmostEqual(evaluate_policy(g, policy, 0).dual_lower_bound, cce)
        for margin, floor in ((0.001, 1.949675), (0.01, 2.444675)):
            lp = evaluate_policy(g, (1 + margin, 1 / 7, 0), 1e-4)
            self.assertAlmostEqual(lp.worst_welfare, floor)
            self.assertAlmostEqual(lp.dual_lower_bound, floor)

    def test_no_positive_window(self):
        f = recipient_floors(5, 4, 1.1)
        self.assertLess(f.nash, 0)
        self.assertEqual(f.window, 0)
        self.assertEqual(f.counts(0.01), (4, 4))

    def test_domains(self):
        for inputs in ((3, 3, 2), (3, 1, 2), (3, 2, 1), (3, 2, math.inf)):
            with self.assertRaises(ValueError):
                recipient_floors(*inputs)
        f = recipient_floors(4, 2, 2)
        for target in (0, 6.1, math.nan):
            with self.assertRaises(ValueError):
                f.counts(target)
        g = ThresholdGame(2, (1,) * 3, (2,) * 3)
        for b in ((0, 0, 0), (1.001, 1, 0), (1.001, 1.001, 0), (1.001, -1, 0)):
            with self.assertRaises(ValueError):
                volunteer_nash_floor(g, b)

    def test_four_workers_tight_budget(self):
        g = ThresholdGame(2, (1,) * 4, (2,) * 4)
        f = recipient_floors(4, 2, 2)
        self.assertAlmostEqual(f.nash, 4 - 1 / math.sqrt(2))
        self.assertAlmostEqual(f.cce, 3.2)
        self.assertEqual(f.counts(3.25), (1, 2))
        b = (1.001, 0, 0, 0)
        self.assertAlmostEqual(volunteer_nash_floor(g, b), f.nash)
        self.assertAlmostEqual(evaluate_policy(g, b, 0).worst_welfare, f.cce)
        optimal = evaluate_policy(g, (1.001, 1 / 23, 0, 0), 0)
        self.assertAlmostEqual(optimal.dual_lower_bound, 3.25)
        self.assertAlmostEqual(optimal.max_payout, 24 / 23 + 0.001)
        for split in ((0.99 / 23, 0, 0), (1 / 46, 1 / 46, 0), (1 / 69,) * 3):
            self.assertLess(evaluate_policy(g, (1.001,) + split, 0).worst_welfare, 3.25)

    def test_grid_includes_asymmetric_mixed_supports(self):
        g = ThresholdGame(2, (1,) * 4, (2,) * 4)
        b = (1.001, 0.9, 0, 0)
        # Only the cheap backup and one other mix, with idle probabilities .5 and .05.
        self.assertAlmostEqual(volunteer_nash_floor(g, b), 8 * 0.975 - 1 - 0.5 - 0.95)

    def test_general_floors_against_independent_checks(self):
        for n, q, v in ((3, 2, 1.25), (5, 3, 2), (6, 2, 2.5), (8, 7, 2)):
            with self.subTest(n=n, q=q, v=v):
                g = ThresholdGame(q, (1,) * n, (v,) * n)
                b = (1.001,) * (q - 1) + (0,) * (n - q + 1)
                f = recipient_floors(n, q, v)
                self.assertAlmostEqual(f.nash, volunteer_nash_floor(g, b))
                self.assertAlmostEqual(f.cce, evaluate_policy(g, b, 0).dual_lower_bound)

    def test_heterogeneous_counts_and_affordability(self):
        policies, comparisons = worker_comparisons()
        counts = {r["case"]: (r["nash_fewest"], r["cce_fewest"]) for r in comparisons}
        self.assertEqual(
            counts, {"original": (1, 2), "costs": (1, 2), "benefits": (1, 1), "four": (1, 2)}
        )
        unequal = [p for p in policies if p["case"] == "costs"]
        singles = [p for p in unequal if p["recipients"] == 1]
        self.assertEqual(len(singles), 3)
        self.assertAlmostEqual(max(p["cce_floor"] for p in singles), 27 / 11)
        self.assertTrue(any(p["nash_pass"] and p["payout"] < 1 for p in unequal))
        self.assertFalse(any(p["nash_pass"] and p["payout"] < 1 for p in singles))

    def test_relative_target_comparison(self):
        rows = normalized_targets()
        self.assertEqual(len(rows), 10)
        self.assertEqual([r["v"] for r in rows if r["gap"] > 1e-8], [2.5, 3])
        self.assertEqual([r["v"] for r in rows if r["cce_fewest"] > r["nash_fewest"]], [3])
        self.assertTrue(all(r["gap"] == 0 for r in rows if r["share"] == 0.9))


if __name__ == "__main__":
    unittest.main()
