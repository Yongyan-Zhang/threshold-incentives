"""Compare numerical budget bounds with exact solutions at positive regret."""

import argparse
import json
from dataclasses import asdict, dataclass
from math import sqrt
from pathlib import Path
from time import perf_counter

from threshold_incentives.benchmarks import minimum_payout_threshold_team, minimum_payout_two_player
from threshold_incentives.model import PolicyEvaluation, ThresholdGame, evaluate_policy
from threshold_incentives.solver import solve_design
from threshold_incentives.zero_regret import THREE_PLAYER_GAME, budget_comparison

from .common import TARGET, TOL, write_csv


@dataclass(frozen=True)
class Case:
    name: str
    game: ThresholdGame
    target: float
    epsilon: float
    budget: float


def symmetric(players: int, required: int) -> ThresholdGame:
    return ThresholdGame(required, (1,) * players, (2,) * players)


UNEQUAL_GAME = ThresholdGame(2, (0.82, 1, 1.18), (1.6, 2, 2.4))
CASES = (
    Case("regret_001", THREE_PLAYER_GAME, TARGET, 0.001, 2.50),
    Case("regret_010", THREE_PLAYER_GAME, TARGET, 0.010, 2.50),
    Case("regret_020", THREE_PLAYER_GAME, TARGET, 0.020, 2.50),
    Case("two_player_switch", symmetric(2, 2), 1.50, 0.06, 1.90),
    Case("three_required_two", symmetric(3, 2), 3.60, 0.02, 2.50),
    Case("four_required_two", symmetric(4, 2), 5.60, 0.004, 2.30),
    Case("four_required_three", symmetric(4, 3), 4.60, 0.004, 3.30),
    Case("heterogeneous", UNEQUAL_GAME, 3.85, 0.01, 2.30),
)


def exact_policy(case: Case) -> PolicyEvaluation:
    """Compute each benchmark analytically, independently of the budget search."""
    game, target, eps = case.game, case.target, case.epsilon
    if game == THREE_PLAYER_GAME and target == TARGET and 0 < eps <= 0.02:
        root = sqrt(eps * (220 - 20 * eps))
        margin = (root - 18 * eps) / (7 + 10 * eps)
        supplement = (1 + 20 * eps + root) / (7 + 10 * eps)
        return evaluate_policy(game, (1 + margin, supplement, 0), eps)

    if game == UNEQUAL_GAME and target == 3.85 and eps == 0.01:
        # The optimal margins split in proportion to the square roots of the loss weights.
        a, b = sqrt(2.78), sqrt(1.40)
        scale = (a + b) / 32
        return evaluate_policy(game, (0.82 + a * scale, 1 + b * scale, 0), eps)

    n = len(game.costs)
    if game.costs != (1,) * n or game.benefits != (2,) * n:
        raise ValueError(f"No analytical solution for {case.name}")
    if n == 2 and game.threshold == 2:
        design = minimum_payout_two_player(target, eps, case.budget)
    else:
        design = minimum_payout_threshold_team(n, game.threshold, 2, target, eps, case.budget)
    if design.status != "verified" or design.evaluation is None:
        raise ValueError(design.reason)
    return design.evaluation


def quota_comparison() -> list[dict]:
    rows = []
    for required in (2, 3):
        game = symmetric(4, required)
        target = 8 - required - 0.40
        epsilon = 0.004
        budget = required + 0.30
        design = minimum_payout_threshold_team(4, required, 2, target, epsilon, budget)
        optimal = design.evaluation
        if design.status != "verified" or optimal is None:
            raise RuntimeError(design.reason)
        margin = optimal.max_payout - required
        equal = (1 + margin / required,) * required + (0,) * (4 - required)
        smaller = margin / (1 + (required - 1) * sqrt(5))
        unequal = (1 + sqrt(5) * smaller,) * (required - 1) + (1 + smaller,) + (0,) * (4 - required)
        for name, bonuses in (("equal", equal), ("unequal", unequal)):
            evaluation = evaluate_policy(game, bonuses, epsilon)
            rows.append(
                {
                    "workers_required": required,
                    "epsilon": epsilon,
                    "target": target,
                    "budget_cap": budget,
                    "candidate_split": name,
                    "bonuses": json.dumps(bonuses),
                    "max_payout": evaluation.max_payout,
                    "worst_welfare": evaluation.worst_welfare,
                    "exact_minimum_payout": optimal.max_payout,
                }
            )
    return rows


def redundancy_comparison() -> list[dict]:
    rows = []
    for players in range(3, 7):
        maximum = 2 * players - 2
        for name, target in (
            ("fixed_loss_0.40", maximum - 0.40),
            ("fraction_0.96", 0.96 * maximum),
        ):
            design = minimum_payout_threshold_team(players, 2, 2, target, 0.004, 2.20)
            policy = design.evaluation
            if design.status != "verified" or policy is None:
                raise RuntimeError(design.reason)
            rows.append(
                {
                    "players": players,
                    "target_rule": name,
                    "max_welfare": maximum,
                    "target": target,
                    "epsilon": 0.004,
                    "cap": 2.20,
                    "min_payout": policy.max_payout,
                    "margin_ratio": (policy.bonuses[0] - 1) / (policy.bonuses[1] - 1),
                    "worst_welfare": policy.worst_welfare,
                }
            )
    return rows


def matched_allocations(solver_rows):
    """Compare reallocations of the same spending above the limiting (1,1/7,0)."""
    rows = []
    for r in solver_rows:
        eps, budget = float(r["epsilon"]), float(r["upper"])
        extra = budget - 8 / 7
        designs = {
            "A_only_increment": (budget - 1 / 7, 1 / 7, 0.0),
            "equal_increment": (1 + extra / 2, 1 / 7 + extra / 2, 0.0),
            "solver_incumbent": tuple(json.loads(r["bonuses"])),
        }
        for name, b in designs.items():
            lp = evaluate_policy(THREE_PLAYER_GAME, b, eps)
            if (
                abs(lp.max_payout - budget) > TOL
                or abs(lp.worst_welfare - lp.dual_lower_bound) > TOL
            ):
                raise RuntimeError(f"Unmatched comparison at epsilon={eps}, {name}")
            if name == "solver_incumbent" and lp.dual_lower_bound < TARGET - TOL:
                raise RuntimeError(f"Incumbent failed verification at epsilon={eps}")
            rows.append(
                dict(
                    epsilon=eps,
                    target=TARGET,
                    budget=budget,
                    increment=extra,
                    allocation=name,
                    bonuses=json.dumps(b),
                    welfare=lp.worst_welfare,
                    dual=lp.dual_lower_bound,
                    meets_target=lp.dual_lower_bound >= TARGET - TOL,
                )
            )
    return rows


def run(output: Path, gap: float, max_nodes: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "quota_comparison.csv", quota_comparison())
    write_csv(output / "redundancy_sweep.csv", redundancy_comparison())

    rows, details, matched = [], [], []
    baseline = budget_comparison(TARGET)
    for case in CASES:
        exact = exact_policy(case)
        if exact.dual_lower_bound < case.target - TOL or exact.max_payout > case.budget + TOL:
            raise RuntimeError(f"Analytical policy failed the LP check for {case.name}")

        start = perf_counter()
        result = solve_design(
            case.game,
            case.target,
            case.epsilon,
            case.budget,
            gap_tolerance=gap,
            max_nodes=max_nodes,
        )
        seconds = perf_counter() - start
        if result.status != "optimal_within_tolerance" or result.evaluation is None:
            raise RuntimeError(f"{case.name}: {result.status} ({result.reason})")

        policy = evaluate_policy(case.game, result.evaluation.bonuses, case.epsilon)
        lower, upper = result.lower_bound, policy.max_payout
        if policy.dual_lower_bound < case.target - TOL or upper > case.budget + TOL:
            raise RuntimeError(f"Invalid solution for {case.name}")
        if lower is None or not lower - TOL <= exact.max_payout <= upper + TOL:
            raise RuntimeError(f"Bounds exclude the analytical optimum for {case.name}")
        if (
            not -TOL <= upper - lower <= gap + TOL
            or abs(result.optimality_gap - (upper - lower)) > TOL
        ):
            raise RuntimeError(f"Invalid budget gap for {case.name}")

        rows.append(
            {
                "case": case.name,
                "workers_required": case.game.threshold,
                "target": case.target,
                "epsilon": case.epsilon,
                "budget": case.budget,
                "status": result.status,
                "lp_nodes": result.nodes_explored,
                "lower_payout_bound": lower,
                "checked_payout": upper,
                "payout_gap": result.optimality_gap,
                "known_minimum": exact.max_payout,
                "checked_worst_welfare": policy.worst_welfare,
                "bonuses": json.dumps(policy.bonuses),
                "seconds": round(seconds, 4),
            }
        )
        details.append({"input": asdict(case), "solver": asdict(result), "exact": asdict(exact)})
        print(f"{case.name}: [{lower:.8f}, {upper:.8f}]  exact {exact.max_payout:.8f}", flush=True)

        if case.game == THREE_PLAYER_GAME and case.target == TARGET:
            matched.append(
                {
                    "target": case.target,
                    "epsilon": case.epsilon,
                    "cap": case.budget,
                    "tolerance": gap,
                    "node_limit": max_nodes,
                    "nash_infimum": baseline.nash_payout_infimum,
                    "exact_cce_infimum": baseline.cce_payout_infimum,
                    "exact_gap": baseline.extra_payout,
                    "lower": lower,
                    "upper": upper,
                    "solver_gap": result.optimality_gap,
                    "slack_extra_low": max(0, lower - baseline.cce_payout_infimum),
                    "slack_extra_high": upper - baseline.cce_payout_infimum,
                    "status": result.status,
                    "nodes": result.nodes_explored,
                    "bonuses": json.dumps(policy.bonuses),
                    "worst_welfare": policy.worst_welfare,
                    "welfare_dual": policy.dual_lower_bound,
                }
            )
    write_csv(output / "solver_benchmarks.csv", rows)
    write_csv(output / "matched_regret.csv", matched)
    write_csv(output / "matched_allocations.csv", matched_allocations(matched))
    (output / "solver_details.json").write_text(
        json.dumps(
            {"gap": gap, "max_nodes": max_nodes, "cases": details}, indent=2, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gap", type=float, default=0.005)
    parser.add_argument("--max-nodes", type=int, default=4000)
    parser.add_argument("--output", type=Path, default=Path("results/positive_regret"))
    args = parser.parse_args()
    run(args.output, args.gap, args.max_nodes)
