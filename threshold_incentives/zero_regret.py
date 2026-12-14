"""Exact Nash and zero-regret benchmarks for the symmetric two-of-three game."""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

from .model import ThresholdGame

THREE_PLAYER_GAME = ThresholdGame(2, (1, 1, 1), (2, 2, 2))


@dataclass(frozen=True)
class BudgetComparison:
    target: float
    nash_payout_infimum: float
    cce_payout_infimum: float

    @property
    def extra_payout(self) -> float:
        return self.cce_payout_infimum - self.nash_payout_infimum


def budget_comparison(target: float | Fraction, benefit: float | Fraction = 2) -> BudgetComparison:
    """Minimum budgets for v >= 2. Use Fraction inputs at exact breakpoints."""
    if not isfinite(benefit) or benefit < 2:
        raise ValueError("the common-benefit benchmark requires a finite benefit >= 2")
    maximum = 3 * benefit - 2
    if not 0 < target <= maximum:
        raise ValueError("the three-player benchmark requires 0 < target <= 3v - 2")
    loss = maximum - target
    nash_extra = min(1, max(0, (1 + benefit * (1 - loss)) / 2))
    failure_cost = maximum + 1
    numerator = failure_cost - (2 * benefit - 1) * loss
    cce_extra = nash_extra
    if numerator > 0:
        # The failure branch binds only below its one-recipient loss.
        failure_extra = numerator / (failure_cost - (benefit - 1) * loss)
        cce_extra = min(1, max(nash_extra, failure_extra))
    return BudgetComparison(float(target), float(1 + nash_extra), float(1 + cce_extra))


def welfare_floors_when_first_works(
    bonus_b: float,
    bonus_c: float,
    benefit: float = 2,
) -> tuple[float, float]:
    """Worst Nash and CCE welfare for b_A > 1 and b_B, b_C < 1."""
    if not isfinite(benefit) or benefit < 2:
        raise ValueError("the common-benefit benchmark requires a finite benefit >= 2")
    if not all(0 <= bonus < 1 for bonus in (bonus_b, bonus_c)):
        raise ValueError("both backup bonuses must be in [0, 1)")
    maximum = 3 * benefit - 2
    failure_cost = maximum + 1
    alpha = benefit / (1 - bonus_b) - 1
    beta = benefit / (1 - bonus_c) - 1
    mixed_loss = (failure_cost + alpha * beta) / ((1 + alpha) * (1 + beta))
    # The other two extreme cases have no excess effort or no failures.
    cce_loss = max(
        mixed_loss,
        failure_cost / (1 + alpha + beta),
        1 / (1 + 1 / alpha + 1 / beta),
    )
    return maximum - mixed_loss, maximum - cce_loss
