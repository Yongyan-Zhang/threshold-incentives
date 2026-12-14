"""Evaluate or optimize bonuses in a threshold public goods game."""

import argparse
import json
from dataclasses import asdict
from math import isfinite, sqrt

from .benchmarks import (
    minimum_payout_three_player,
    minimum_payout_threshold_team,
    minimum_payout_two_player,
)
from .model import ThresholdGame, evaluate_policy
from .solver import solve_design


def _finite_float(value: str) -> float:
    number = float(value)
    if not isfinite(number):
        raise argparse.ArgumentTypeError("enter a finite number")
    return number


def _run_pilot() -> None:
    two = ThresholdGame(2, (1.0, 1.0), (2.0, 2.0))
    three = ThresholdGame(2, (1.0,) * 3, (2.0,) * 3)
    low_margin = 0.5 / (1 + sqrt(3))
    cases = [
        ("2 players, no bonus", two, (0, 0), 0.02),
        ("2 players, equal split", two, (0.625, 0.625), 0.02),
        ("2 players, one recipient", two, (1.25, 0), 0.02),
        ("2 players, one recipient", two, (1.90, 0), 0.06),
        ("2 players, split", two, (1.72, 0.18), 0.06),
        ("3 players, one recipient", three, (1.25, 0, 0), 0),
        ("3 players, one recipient", three, (2.50, 0, 0), 0.02),
        ("3 players, equal split", three, (2.50 / 3,) * 3, 0.02),
        ("3 players, equal pair", three, (1.25, 1.25, 0), 0.02),
        ("3 players, unequal pair", three, (1.5 - low_margin, 1 + low_margin, 0), 0.02),
    ]
    print(f"{'Policy':<28} {'Regret':>8} {'Budget':>10} {'Welfare':>10}")
    for name, game, bonuses, epsilon in cases:
        policy = evaluate_policy(game, bonuses, epsilon)
        print(f"{name:<28} {epsilon:>8g} {policy.max_payout:>10.5f} {policy.worst_welfare:>10.5f}")

    print(f"\n{'Optimal policy':<15} {'Target':>8} {'Regret':>8} {'Budget':>10}   Bonuses")
    for name, design in [
        ("2 players", minimum_payout_two_player(1.50, 0.02, 1.90)),
        ("2 players", minimum_payout_two_player(1.50, 0.06, 1.90)),
        ("3 players", minimum_payout_three_player(3.60, 0.02, 2.50)),
    ]:
        policy = design.evaluation
        if design.status != "verified" or policy is None:
            raise RuntimeError(f"Pilot design failed for {name}. {design.reason}")
        bonuses = ", ".join(f"{b:.5f}" for b in policy.bonuses)
        print(
            f"{name:<15} {design.target:>8.2f} {design.epsilon:>8g} {policy.max_payout:>10.5f}   {bonuses}"
        )


def add_game_arguments(parser):
    parser.add_argument("--threshold", type=int, required=True)
    parser.add_argument("--costs", type=_finite_float, nargs="+", required=True)
    parser.add_argument("--benefits", type=_finite_float, nargs="+", required=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pilot", help="compare sample policies for two and three players")

    evaluate = commands.add_parser("evaluate", help="check the worst welfare of a bonus vector")
    add_game_arguments(evaluate)
    evaluate.add_argument("--bonuses", type=_finite_float, nargs="+", required=True)
    evaluate.add_argument("--epsilon", type=_finite_float, required=True)

    design = commands.add_parser("design", help="solve a symmetric benchmark")
    design.add_argument("--players", type=int, required=True)
    design.add_argument("--threshold", type=int, default=2)
    design.add_argument("--benefit", type=_finite_float, default=2.0)
    design.add_argument("--target", type=_finite_float, required=True)
    design.add_argument("--epsilon", type=_finite_float, required=True)
    design.add_argument("--budget", type=_finite_float, required=True)

    solve = commands.add_parser(
        "solve", help="bound the minimum payout for a general threshold game"
    )
    add_game_arguments(solve)
    solve.add_argument("--target", type=_finite_float, required=True)
    solve.add_argument("--epsilon", type=_finite_float, required=True)
    solve.add_argument("--budget", type=_finite_float, required=True)
    solve.add_argument("--gap", type=_finite_float, default=0.005)
    solve.add_argument("--max-nodes", type=int, default=4000)

    args = parser.parse_args()
    try:
        if args.command == "pilot":
            _run_pilot()
            return 0
        if args.command == "evaluate":
            game = ThresholdGame(args.threshold, tuple(args.costs), tuple(args.benefits))
            policy = evaluate_policy(game, args.bonuses, args.epsilon)
            print(json.dumps({"game": asdict(game), **asdict(policy)}, indent=2, allow_nan=False))
            return 0
        if args.command == "solve":
            game = ThresholdGame(args.threshold, tuple(args.costs), tuple(args.benefits))
            search = solve_design(
                game,
                args.target,
                args.epsilon,
                args.budget,
                gap_tolerance=args.gap,
                max_nodes=args.max_nodes,
            )
            print(json.dumps({"game": asdict(game), **asdict(search)}, indent=2, allow_nan=False))
            return {
                "optimal_within_tolerance": 0,
                "infeasible": 1,
                "numerical_failure": 2,
                "search_limit": 3,
            }[search.status]

        if args.players == 2:
            if args.threshold != 2 or args.benefit != 2:
                parser.error("The two-player benchmark requires threshold 2 and benefit 2.")
            result = minimum_payout_two_player(args.target, args.epsilon, args.budget)
        else:
            result = minimum_payout_threshold_team(
                args.players, args.threshold, args.benefit, args.target, args.epsilon, args.budget
            )
        print(json.dumps(asdict(result), indent=2, allow_nan=False))
        return {"verified": 0, "infeasible": 1, "unsupported": 2, "numerical_failure": 2}[
            result.status
        ]
    except (ValueError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
