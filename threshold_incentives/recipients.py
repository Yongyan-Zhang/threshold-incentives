"""Minimum recipient counts and Nash equilibria with one contribution left."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import fsum, isfinite, prod

from .model import ThresholdGame


@dataclass(frozen=True)
class RecipientFloors:
    """Welfare when exactly q-1 workers are forced and all backups are unpaid."""

    quota: int
    maximum: float
    nash: float
    cce: float

    def counts(self, target: float) -> tuple[int, int]:
        """Return minimum Nash and CCE counts without a budget cap."""
        # Compare rational targets in the same representation as the floors.
        target = float(target)
        if not 0 < target <= self.maximum:
            raise ValueError("Require a feasible, strictly positive target")
        return tuple(self.quota - 1 if target <= w else self.quota for w in (self.nash, self.cce))

    @property
    def window(self) -> float:
        """Length of the positive target interval needing an extra recipient."""
        return max(0.0, self.nash - max(0.0, self.cce))


def recipient_floors(n: int, q: int, benefit: float) -> RecipientFloors:
    """Closed forms for identical workers, unit costs, 2 <= q < n and v > 1."""
    if not (
        isinstance(n, int)
        and isinstance(q, int)
        and 2 <= q < n
        and isfinite(benefit)
        and benefit > 1
    ):
        raise ValueError("Require integer 2 <= q < n and a finite benefit > 1")
    m = n - q + 1
    # Round only at the end so a target on the boundary (e.g. 7/3) stays feasible.
    v = Fraction(benefit)
    maximum = n * v - q
    u = 1 / v if m == 2 else float(v) ** (-1 / (m - 1))
    nash = n * (v - 1) - (q - 1) * u
    cce = maximum - (n * v - 1) * (m - 1) / (m * v - 1)
    return RecipientFloors(q, float(maximum), float(nash), float(cce))


def volunteer_nash_floor(game: ThresholdGame, bonuses: Sequence[float]) -> float:
    """Enumerate mixed supports with q-1 players paid above cost.

    The remaining players must prefer to contribute iff pivotal.
    """
    c, v = game.costs, game.benefits
    if len(bonuses) != len(c) or any(not isfinite(b) or b < 0 for b in bonuses):
        raise ValueError("Require a finite nonnegative bonus per worker")
    forced = [i for i, b in enumerate(bonuses) if b > c[i]]
    backup = [i for i, b in enumerate(bonuses) if b <= c[i]]
    if len(forced) != game.threshold - 1 or any(not 0 < c[i] - bonuses[i] < v[i] for i in backup):
        raise ValueError("Need q-1 forced workers and strict volunteer incentives")
    total = fsum(v)
    fixed = fsum(c[i] for i in forced)
    # Every pure equilibrium has a single volunteer.
    worst = total - fixed - max(c[i] for i in backup)
    ratios = {i: (c[i] - bonuses[i]) / v[i] for i in backup}
    min_ratio = min(ratios.values())
    for size in range(2, len(backup) + 1):
        for support in combinations(backup, size):
            # x = probability of no volunteer. A mixer i idles with
            # probability x/ratios[i]. Outsiders require x <= ratios[i].
            x = prod(ratios[i] for i in support) ** (1 / (size - 1))
            if x > min_ratio:
                continue
            effort = fsum(c[i] * (1 - x / ratios[i]) for i in support)
            worst = min(worst, total * (1 - x) - fixed - effort)
    return worst
