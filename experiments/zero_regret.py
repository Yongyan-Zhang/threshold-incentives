"""Reproduce the exact three-player comparison and check it with welfare LPs."""

import argparse
import json
from dataclasses import asdict
from itertools import product
from math import isclose
from pathlib import Path

from threshold_incentives.model import PolicyEvaluation, evaluate_policy, game_matrices
from threshold_incentives.zero_regret import (
    THREE_PLAYER_GAME,
    budget_comparison,
    welfare_floors_when_first_works,
)

from .common import EFFORT_MARGIN, policy_near_infimum, write_csv

DEFAULT_OUTPUT = Path("results/zero_regret")


def validate_fixed_policies() -> int:
    """Compare the closed form with independent LPs for 220 bonus schedules."""
    count = 0
    for total_index, split_index in product(range(1, 21), range(11)):
        total = total_index / 21
        share = split_index / 10
        bonus_b = total * share
        bonus_c = total * (1 - share)
        _, exact = welfare_floors_when_first_works(bonus_b, bonus_c)
        lp = evaluate_policy(THREE_PLAYER_GAME, (1 + EFFORT_MARGIN, bonus_b, bonus_c), 0)
        if not isclose(lp.worst_welfare, exact, abs_tol=1e-8):
            raise RuntimeError(f"Closed form and LP disagree at bonuses {lp.bonuses}")
        count += 1
    return count


def witness_rounds(evaluation: PolicyEvaluation) -> list[dict]:
    profiles, welfare, base_gains, bonus_coefficients = game_matrices(THREE_PLAYER_GAME)
    rows = []
    work_deviation_of_b = 3  # Rows list each player's idle deviation before the work deviation.
    for index, actions in enumerate(profiles):
        profile = "".join(map(str, actions))
        probability = evaluation.outcome_probabilities[profile]
        if probability <= 1e-9:
            continue
        gain = base_gains[work_deviation_of_b, index]
        gain += bonus_coefficients[work_deviation_of_b, index] * evaluation.bonuses[1]
        contributors = [name for name, action in zip("ABC", actions) if action]
        rows.append(
            {
                "profile": profile,
                "contributors": contributors,
                "probability": probability,
                "success": len(contributors) >= THREE_PLAYER_GAME.threshold,
                "welfare": float(welfare[index]),
                "team_b_gain_from_always_contributing": float(gain),
            }
        )
    return sorted(rows, key=lambda row: (len(row["contributors"]), row["contributors"]))


def run(output: Path) -> None:
    checks = validate_fixed_policies()
    targets = sorted({7 / 3} | {index / 100 for index in range(1, 401)})
    comparisons = [budget_comparison(target) for target in targets]
    rows = []
    for comparison in comparisons:
        policy = policy_near_infimum(comparison.cce_payout_infimum)
        lp = evaluate_policy(THREE_PLAYER_GAME, policy, 0)
        if lp.dual_lower_bound < comparison.target - 1e-8:
            raise RuntimeError(f"Policy {policy} misses welfare target {comparison.target}")
        rows.append(
            {
                **asdict(comparison),
                "extra_payout": comparison.extra_payout,
                "checked_cce_payout": lp.max_payout,
                "checked_cce_welfare": lp.worst_welfare,
            }
        )

    peak = max(comparisons, key=lambda row: row.extra_payout)
    nash_policy = policy_near_infimum(peak.nash_payout_infimum)
    nash_floor, _ = welfare_floors_when_first_works(*nash_policy[1:])
    baseline = evaluate_policy(THREE_PLAYER_GAME, nash_policy, 0)
    second_policy = evaluate_policy(
        THREE_PLAYER_GAME, policy_near_infimum(peak.cce_payout_infimum), 0
    )
    witness = {
        "game": asdict(THREE_PLAYER_GAME),
        "regret_tolerance": 0,
        "margin_above_effort_cost": EFFORT_MARGIN,
        "fixed_policy_lp_checks": checks,
        "welfare_targets_checked": len(rows),
        "peak_budget_gap": {**asdict(peak), "extra_payout": peak.extra_payout},
        "nash_welfare_floor_of_baseline": nash_floor,
        "baseline_evaluated_under_zero_regret": asdict(baseline),
        "cce_design_checked": asdict(second_policy),
        "rounds": witness_rounds(baseline),
    }
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "welfare_budget_curves.csv", rows)
    (output / "zero_regret_witness.json").write_text(
        json.dumps(witness, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Checked {checks} fixed bonus schedules and {len(rows)} welfare targets.")
    print(f"Largest gap: {peak.extra_payout:.9f} at target {peak.target:.2f}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
