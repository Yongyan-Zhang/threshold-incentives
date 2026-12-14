"""Numerical branch and bound for the outer bonus design problem."""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import combinations, count, islice
from math import fsum, isfinite
from typing import Literal

import numpy as np
from scipy.optimize import linprog, minimize

from .model import PolicyEvaluation, ThresholdGame, evaluate_policy, game_matrices


@dataclass(frozen=True)
class DesignSearchResult:
    status: Literal["optimal_within_tolerance", "infeasible", "search_limit", "numerical_failure"]
    reason: str
    target: float
    epsilon: float
    budget: float
    lower_bound: float | None
    optimality_gap: float | None
    nodes_explored: int
    evaluation: PolicyEvaluation | None


@dataclass(frozen=True)
class _Box:
    lower: np.ndarray
    upper: np.ndarray


@dataclass(frozen=True)
class _RelaxedPolicy:
    lower_bound: float
    bonuses: np.ndarray
    errors: np.ndarray


class _DesignProblem:
    def __init__(self, game: ThresholdGame, target: float, epsilon: float, budget: float):
        self.game = game
        self.target = target
        self.epsilon = epsilon
        self.budget = budget
        self.players = len(game.costs)
        _, self.welfare, self.gains, self.coefficients = game_matrices(game)
        self.objective = np.r_[np.ones(self.players), np.zeros(4 * self.players)]
        groups: dict[tuple[float, float], list[int]] = {}
        for i, attributes in enumerate(zip(game.costs, game.benefits)):
            groups.setdefault(attributes, []).append(i)
        self.groups = tuple(groups.values())
        self.ordering_rows = []
        for indices in self.groups:
            for earlier, later in zip(indices, indices[1:]):
                row = np.zeros(5 * self.players)
                row[earlier], row[later] = -1, 1
                self.ordering_rows.append(row)
        self.best: PolicyEvaluation | None = None
        self.last_policy: tuple[float, ...] | None = None
        self.last_evaluation: PolicyEvaluation | None = None

    def initial_box(self) -> _Box:
        # At least k bonuses are as large as the k-th in an ordered group.
        upper = np.empty(self.players)
        for group in self.groups:
            for k, i in enumerate(group, 1):
                upper[i] = self.budget / k
        return _Box(np.zeros(self.players), upper)

    def evaluate(self, bonuses: np.ndarray) -> PolicyEvaluation:
        policy = tuple(float(max(value, 0)) for value in bonuses)
        if policy != self.last_policy or self.last_evaluation is None:
            evaluation = evaluate_policy(self.game, policy, self.epsilon)
            if (
                evaluation.max_payout <= self.budget
                and evaluation.dual_lower_bound >= self.target
                and (self.best is None or evaluation.max_payout < self.best.max_payout)
            ):
                self.best = evaluation
            self.last_policy = policy
            self.last_evaluation = evaluation
        return self.last_evaluation

    def seed_incumbent(self) -> None:
        """Try threshold-sized coalitions and refine a few starts locally."""
        n = self.players
        budget = self.budget
        costs = np.asarray(self.game.costs)
        ordered = sorted(range(n), key=lambda i: (costs[i], i))
        seeds = [np.zeros(n), np.full(n, budget / n)]
        for size in range(1, self.game.threshold + 1):
            for group in islice(combinations(ordered, size), 12):
                paid = list(group)
                remainder = budget - fsum(costs[paid])
                if remainder <= 0:
                    continue
                seed = np.zeros(n)
                seed[paid] = costs[paid] + remainder / size
                seeds.append(seed)
                if size == self.game.threshold and size > 1:
                    unequal = seed.copy()
                    shift = remainder / (3 * size)
                    unequal[paid[0]] += shift
                    unequal[paid[-1]] -= shift
                    seeds.append(unequal)
                if size == 1:
                    for other in ordered:
                        if other != paid[0]:
                            split = seed.copy()
                            split[paid[0]] -= 0.2 * remainder
                            split[other] += 0.2 * remainder
                            seeds.append(split)

        ranked = []
        seen = set()
        for seed in seeds:
            if tuple(seed) in seen:
                continue
            seen.add(tuple(seed))
            try:
                ranked.append((self.evaluate(seed).dual_lower_bound, seed))
            except RuntimeError:
                continue

        def welfare_constraint(bonuses):
            value = self.evaluate(bonuses).worst_welfare
            # Leave a small numerical margin for the independent dual check.
            return value - self.target - 1e-9 * max(1, abs(self.target))

        def welfare_jacobian(bonuses):
            evaluation = self.evaluate(bonuses)
            probabilities = np.asarray(list(evaluation.outcome_probabilities.values()))
            weights = np.asarray(evaluation.dual_weights).ravel()
            return (weights * (self.coefficients @ probabilities)).reshape(n, 2).sum(axis=1)

        for _, seed in sorted(ranked, key=lambda candidate: -candidate[0])[:4]:
            try:
                candidate = minimize(
                    np.sum,
                    seed,
                    jac=lambda _: np.ones(n),
                    method="SLSQP",
                    bounds=[(0.0, budget)] * n,
                    constraints=[
                        {"type": "ineq", "fun": welfare_constraint, "jac": welfare_jacobian},
                        {
                            "type": "ineq",
                            "fun": lambda b: budget - np.sum(b),
                            "jac": lambda _: -np.ones(n),
                        },
                    ],
                    options={"ftol": 1e-10, "maxiter": 60},
                )
                self.evaluate(candidate.x)
            except (RuntimeError, ValueError):
                continue

    def relax(self, box: _Box, payout_cap: float) -> _RelaxedPolicy | None:
        n = self.players
        lower_payout = fsum(box.lower)
        if lower_payout > payout_cap:
            return None
        upper = np.minimum(box.upper, box.lower + (payout_cap - lower_payout))
        mu = slice(n, 3 * n)
        products = slice(3 * n, 5 * n)

        # Normalize the dual weights so sum(mu) <= 1.
        inverse_m = self.epsilon / (float(np.max(self.welfare)) - self.target)
        certificate = np.zeros((len(self.welfare), 5 * n))
        certificate[:, mu] = -(self.gains - self.epsilon).T
        certificate[:, products] = -self.coefficients.T
        rhs = list((self.welfare - self.target) * inverse_m)
        rows = [*certificate, self.objective]
        rhs.append(payout_cap)
        row = np.zeros(5 * n)
        row[mu] = 1
        rows.append(row)
        rhs.append(1.0)
        rows.extend(self.ordering_rows)
        rhs.extend([0.0] * len(self.ordering_rows))

        # McCormick bounds for each deviation and for their sum per player.
        for i, (lo, hi) in enumerate(zip(box.lower, upper)):
            for indices in ([2 * i], [2 * i + 1], [2 * i, 2 * i + 1]):
                multiplier_indices = n + np.asarray(indices)
                product_indices = 3 * n + np.asarray(indices)
                lower_left = np.zeros(5 * n)
                lower_left[multiplier_indices] = lo
                lower_left[product_indices] = -1
                upper_left = lower_left.copy()
                upper_left[multiplier_indices] = hi
                bonus = np.zeros(5 * n)
                bonus[i] = 1
                rows.extend([lower_left, upper_left + bonus, -upper_left, -lower_left - bonus])
                rhs.extend([0.0, hi, 0.0, -lo])

        matrix = np.asarray(rows)
        rhs = np.asarray(rhs)
        lower_bounds = np.r_[box.lower, np.zeros(4 * n)]
        upper_bounds = np.r_[upper, np.ones(2 * n), np.repeat(upper, 2)]
        result = linprog(
            self.objective,
            A_ub=matrix,
            b_ub=rhs,
            bounds=list(zip(lower_bounds, upper_bounds)),
            method="highs",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if result.status == 2:
            return None
        if not result.success:
            raise RuntimeError(f"Relaxation failed with status {result.status}. {result.message}")

        # Minimize the Lagrangian over the box to get a lower bound.
        weights = np.maximum(-result.ineqlin.marginals, 0)
        reduced = self.objective + matrix.T @ weights
        endpoint = np.where(reduced >= 0, lower_bounds, upper_bounds)
        terms = np.r_[reduced * endpoint, -weights * rhs]
        bound = fsum(terms) - 1e-10 * max(1, fsum(np.abs(terms)))
        b = result.x[:n]
        if not isfinite(bound) or not np.all(np.isfinite(result.x)):
            raise RuntimeError("Relaxation returned a nonfinite solution or lower bound.")
        errors = np.max(
            np.abs(result.x[products] - np.repeat(b, 2) * result.x[mu]).reshape(n, 2), axis=1
        )
        return _RelaxedPolicy(max(lower_payout, bound), b, errors)


def _split(box: _Box, policy: _RelaxedPolicy) -> tuple[_Box, _Box] | None:
    widths = box.upper - box.lower
    splittable = widths > 1e-10 * max(1, np.max(box.upper))
    if not np.any(splittable):
        return None
    scores = policy.errors if np.max(policy.errors[splittable]) > 1e-10 else widths
    index = int(np.argmax(np.where(splittable, scores, -1)))
    lo = box.lower[index]
    hi = box.upper[index]
    point = float(
        np.clip(policy.bonuses[index], lo + 0.25 * widths[index], hi - 0.25 * widths[index])
    )
    left_upper = box.upper.copy()
    right_lower = box.lower.copy()
    left_upper[index] = point
    right_lower[index] = point
    return _Box(box.lower, left_upper), _Box(right_lower, box.upper)


def solve_design(
    game: ThresholdGame,
    target: float,
    epsilon: float,
    budget: float,
    *,
    gap_tolerance: float = 0.005,
    max_nodes: int = 4000,
) -> DesignSearchResult:
    """Bound the minimum budget by branching on bonus intervals.

    The dual multiplier bound requires epsilon > 0. Bounds use floating-point LPs.
    """
    if not isfinite(target):
        raise ValueError("target must be finite")
    if not isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if not isfinite(budget) or budget < 0:
        raise ValueError("budget must be finite and nonnegative")
    if not isfinite(gap_tolerance) or gap_tolerance < 0:
        raise ValueError("gap tolerance must be finite and nonnegative")
    if not isinstance(max_nodes, int) or max_nodes < 0:
        raise ValueError("max nodes must be a nonnegative integer")

    problem = _DesignProblem(game, target, epsilon, budget)
    nodes = 0
    sequence = count()
    queue: list[tuple[float, int, _Box]] = []

    def finish(status, reason, lower):
        candidate = problem.best
        gap = None if candidate is None or lower is None else max(0, candidate.max_payout - lower)
        return DesignSearchResult(
            status, reason, target, epsilon, budget, lower, gap, nodes, candidate
        )

    if not np.all(np.isfinite(problem.welfare)) or not np.all(np.isfinite(problem.gains)):
        return finish("numerical_failure", "Game payoffs exceed floating-point range.", 0.0)
    if target <= float(np.min(problem.welfare)):
        try:
            problem.evaluate(np.zeros(problem.players))
        except RuntimeError as exc:
            return finish("numerical_failure", str(exc), 0.0)
        if problem.best is None:
            return finish(
                "numerical_failure", "The zero-bonus certificate did not pass verification.", 0.0
            )
        return finish("optimal_within_tolerance", "Every outcome meets the welfare floor.", 0.0)
    if target > float(np.max(problem.welfare)):
        return finish("infeasible", "The maximum possible welfare is below the target.", None)
    if target == float(np.max(problem.welfare)):
        return finish(
            "infeasible",
            "A positive regret tolerance allows some mass on lower-welfare outcomes.",
            None,
        )

    problem.seed_incumbent()
    heappush(queue, (0.0, next(sequence), problem.initial_box()))
    while queue:
        incumbent = problem.best
        cutoff = incumbent.max_payout if incumbent is not None else budget
        global_bound = min(queue[0][0], cutoff)
        if incumbent is not None and cutoff - global_bound <= gap_tolerance:
            return finish(
                "optimal_within_tolerance",
                "The payout bounds meet the requested gap.",
                global_bound,
            )
        if nodes >= max_nodes:
            return finish("search_limit", "The relaxation node limit was reached.", global_bound)

        parent_bound, _, box = heappop(queue)
        nodes += 1
        try:
            relaxed = problem.relax(box, cutoff)
        except (RuntimeError, ValueError) as exc:
            return finish("numerical_failure", str(exc), global_bound)
        if relaxed is None:
            continue
        bound = max(parent_bound, relaxed.lower_bound)
        try:
            problem.evaluate(relaxed.bonuses)
        except RuntimeError:
            pass
        if problem.best is not None and bound >= problem.best.max_payout:
            continue
        children = _split(box, relaxed)
        if children is None:
            unresolved = min(bound, queue[0][0]) if queue else bound
            if problem.best is not None and problem.best.max_payout - unresolved <= gap_tolerance:
                return finish(
                    "optimal_within_tolerance",
                    "The payout bounds meet the requested gap.",
                    unresolved,
                )
            return finish(
                "numerical_failure", "A bonus interval reached numerical resolution.", unresolved
            )
        for child in children:
            heappush(queue, (bound, next(sequence), child))

    if problem.best is not None:
        return finish(
            "optimal_within_tolerance",
            "Every unresolved box was eliminated.",
            problem.best.max_payout,
        )
    return finish("infeasible", "All bonus boxes were excluded by the LP relaxations.", None)
