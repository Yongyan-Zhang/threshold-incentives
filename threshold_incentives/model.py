"""Payoffs, deviation gains and the welfare LP."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from math import fsum, isfinite

import numpy as np
from scipy.optimize import linprog

CHECK_TOLERANCE = 1e-8


@dataclass(frozen=True)
class ThresholdGame:
    """Each player receives their completion benefit when the threshold is met."""

    threshold: int
    costs: tuple[float, ...]
    benefits: tuple[float, ...]

    def __post_init__(self) -> None:
        costs = tuple(float(value) for value in self.costs)
        benefits = tuple(float(value) for value in self.benefits)
        if not isinstance(self.threshold, int) or not 1 <= self.threshold <= len(costs):
            raise ValueError("threshold must be an integer between 1 and the number of players")
        if len(costs) != len(benefits):
            raise ValueError("provide one cost and one benefit per player")
        if any(not isfinite(value) or value < 0 for value in costs + benefits):
            raise ValueError("costs and benefits must be finite and nonnegative")
        object.__setattr__(self, "costs", costs)
        object.__setattr__(self, "benefits", benefits)


@dataclass(frozen=True)
class PolicyEvaluation:
    bonuses: tuple[float, ...]
    max_payout: float
    epsilon: float
    worst_welfare: float
    outcome_probabilities: dict[str, float]
    deviation_gains: tuple[tuple[float, float], ...]
    dual_weights: tuple[tuple[float, float], ...]
    dual_lower_bound: float


def game_matrices(game: ThresholdGame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return profiles, welfare, base regret rows, and bonus coefficients.

    Profiles are binary rows in lexicographic order. Regret rows enumerate the
    idle and work deviations for each player, in that order.
    """
    players = len(game.costs)
    profiles = np.asarray(list(product((0, 1), repeat=players)))
    success = profiles.sum(axis=1) >= game.threshold
    baseline = success[:, None] * game.benefits - profiles * game.costs
    index = {tuple(profile): row for row, profile in enumerate(profiles)}
    gains = []
    coefficients = []
    for player in range(players):
        for fixed_action in (0, 1):
            alternate = profiles.copy()
            alternate[:, player] = fixed_action
            rows = [index[tuple(profile)] for profile in alternate]
            gains.append(baseline[rows, player] - baseline[:, player])
            coefficients.append(fixed_action - profiles[:, player])
    return profiles, baseline.sum(axis=1), np.asarray(gains), np.asarray(coefficients)


def evaluate_policy(
    game: ThresholdGame, bonuses: Sequence[float], epsilon: float
) -> PolicyEvaluation:
    """Minimize welfare over all epsilon-coarse correlated equilibria."""
    bonuses = tuple(float(value) for value in bonuses)
    if len(bonuses) != len(game.costs) or any(not isfinite(b) or b < 0 for b in bonuses):
        raise ValueError("provide one finite, nonnegative bonus per player")
    if not isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")

    profiles, welfare, base_gains, coefficients = game_matrices(game)
    gains = base_gains + coefficients * np.repeat(bonuses, 2)[:, None]
    result = linprog(
        c=welfare,
        A_ub=gains,
        b_ub=np.full(len(gains), epsilon),
        A_eq=np.ones((1, len(profiles))),
        b_eq=[1.0],
        bounds=(0, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"Welfare LP failed with status {result.status}. {result.message}")

    probabilities = result.x
    expected_gains = gains @ probabilities
    value = float(welfare @ probabilities)
    weights = np.maximum(-result.ineqlin.marginals, 0)
    dual_bound = float(np.min(welfare + gains.T @ weights) - epsilon * weights.sum())
    if (
        probabilities.min() < -CHECK_TOLERANCE
        or abs(probabilities.sum() - 1) > CHECK_TOLERANCE
        or np.max(expected_gains - epsilon) > CHECK_TOLERANCE
        or not isfinite(dual_bound)
        or abs(value - dual_bound) > CHECK_TOLERANCE * max(1, abs(value))
    ):
        raise RuntimeError("Welfare LP failed the numerical primal or dual checks")

    return PolicyEvaluation(
        bonuses=bonuses,
        max_payout=fsum(bonuses),
        epsilon=epsilon,
        worst_welfare=value,
        outcome_probabilities={
            "".join(map(str, profile)): float(prob)
            for profile, prob in zip(profiles, probabilities)
        },
        deviation_gains=tuple((float(lo), float(hi)) for lo, hi in expected_gains.reshape(-1, 2)),
        dual_weights=tuple((float(lo), float(hi)) for lo, hi in weights.reshape(-1, 2)),
        dual_lower_bound=dual_bound,
    )
