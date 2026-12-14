"""Exact benchmarks for symmetric binary effort games."""

from dataclasses import dataclass
from math import fsum, isfinite, sqrt
from typing import Literal

from .model import CHECK_TOLERANCE, PolicyEvaluation, ThresholdGame, evaluate_policy


@dataclass(frozen=True)
class DesignResult:
    status: Literal["verified", "infeasible", "unsupported", "numerical_failure"]
    reason: str
    target: float
    epsilon: float
    budget: float
    evaluation: PolicyEvaluation | None = None


def _verify_design(
    game: ThresholdGame,
    bonuses: tuple[float, ...],
    target: float,
    epsilon: float,
    budget: float,
    above_cost: int,
) -> DesignResult:
    if fsum(bonuses) > budget + CHECK_TOLERANCE:
        return DesignResult(
            "infeasible", "Minimum payout exceeds the cap.", target, epsilon, budget
        )
    if any(bonus <= 1 for bonus in bonuses[:above_cost]):
        return DesignResult(
            "numerical_failure", "An incentive margin rounded to zero.", target, epsilon, budget
        )
    try:
        policy = evaluate_policy(game, bonuses, epsilon)
    except RuntimeError as error:
        return DesignResult("numerical_failure", str(error), target, epsilon, budget)
    if policy.dual_lower_bound + CHECK_TOLERANCE < target:
        return DesignResult(
            "numerical_failure",
            "LP welfare check fell below the target.",
            target,
            epsilon,
            budget,
            policy,
        )
    return DesignResult(
        "verified", "Analytic minimum checked by LP.", target, epsilon, budget, policy
    )


def minimum_payout_two_player(target: float, epsilon: float, budget: float) -> DesignResult:
    """Solve the benchmark in which both players work at cost 1 for benefit 2 each."""
    if not (0 < target < 2 and 0 < epsilon < 1 and 0 <= budget < 2):
        return DesignResult(
            "unsupported",
            "Requires 0 < target < 2, 0 < epsilon < 1 and 0 <= budget < 2.",
            target,
            epsilon,
            budget,
        )
    if budget <= 1:
        return DesignResult(
            "infeasible", "A positive target requires a bonus above 1.", target, epsilon, budget
        )

    ratio = epsilon / (2 - target)
    if ratio >= 1 / (4 + 2 * sqrt(3)):
        return DesignResult(
            "infeasible", "The target requires at least 2 in payout.", target, epsilon, budget
        )
    second = 0.0
    if ratio > 1 / (6 + 2 * sqrt(6)):
        k = 1 / ratio
        second = (3 + sqrt(6 * k - 3)) / k - 1
    first = 1 + (5 - second) * ratio / (1 + second - 3 * ratio)
    return _verify_design(
        ThresholdGame(2, (1, 1), (2, 2)), (first, second), target, epsilon, budget, 1
    )


def minimum_payout_threshold_team(
    players: int, required: int, benefit: float, target: float, epsilon: float, budget: float
) -> DesignResult:
    """Solve the high-welfare capped regime with unit costs and at least one backup."""
    if not (
        isinstance(players, int)
        and isinstance(required, int)
        and 2 <= required < players
        and isfinite(benefit)
        and benefit > 1
    ):
        return DesignResult(
            "unsupported",
            "Requires 2 <= threshold < players and a finite benefit above 1.",
            target,
            epsilon,
            budget,
        )
    loss = players * benefit - required - target
    budget_limit = required + min(1, (benefit - 1) / (players - 1))
    if not (
        0 < loss < (benefit - 1) / benefit
        and isfinite(epsilon)
        and epsilon > 0
        and 0 <= budget <= budget_limit
    ):
        return DesignResult(
            "unsupported",
            f"Requires a welfare loss in (0, {(benefit - 1)/benefit:g}), "
            f"finite epsilon > 0 and 0 <= budget <= {budget_limit:g}.",
            target,
            epsilon,
            budget,
        )
    if budget <= required:
        return DesignResult(
            "infeasible",
            f"This target requires {required} bonuses above 1.",
            target,
            epsilon,
            budget,
        )
    slack = loss - (players - required) * epsilon
    if slack <= 0:
        return DesignResult(
            "infeasible",
            "The target leaves insufficient slack at this regret tolerance.",
            target,
            epsilon,
            budget,
        )

    high_weight = (players - 1) * benefit - 1
    low_weight = benefit - 1
    high_root, low_root = sqrt(high_weight), sqrt(low_weight)
    equal_constant = (players * benefit - 2) * required**2 / 2
    unequal_constant = ((required - 1) * high_root + low_root) ** 2

    if equal_constant <= unequal_constant:
        margin_total = epsilon * equal_constant / slack
        selected = (1 + margin_total / required,) * required
    else:
        margin_total = epsilon * unequal_constant / slack
        unit = margin_total / ((required - 1) * high_root + low_root)
        selected = (1 + high_root * unit,) * (required - 1) + (1 + low_root * unit,)
    bonuses = selected + (0.0,) * (players - required)
    game = ThresholdGame(required, (1.0,) * players, (benefit,) * players)
    return _verify_design(game, bonuses, target, epsilon, budget, required)


def minimum_payout_redundant_team(
    players: int, benefit: float, target: float, epsilon: float, budget: float
) -> DesignResult:
    """Exact benchmark when any two identical workers can finish the task."""
    return minimum_payout_threshold_team(players, 2, benefit, target, epsilon, budget)


def minimum_payout_three_player(target: float, epsilon: float, budget: float) -> DesignResult:
    """Two of three players must contribute. Each values success at two."""
    return minimum_payout_redundant_team(3, 2.0, target, epsilon, budget)
