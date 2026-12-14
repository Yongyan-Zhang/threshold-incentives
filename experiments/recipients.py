"""Compare recipient counts across thresholds, costs and benefits."""

import argparse
import json
from fractions import Fraction
from itertools import combinations
from math import isclose
from pathlib import Path

from threshold_incentives.model import ThresholdGame, evaluate_policy
from threshold_incentives.recipients import recipient_floors, volunteer_nash_floor
from threshold_incentives.zero_regret import THREE_PLAYER_GAME, budget_comparison

from .benefit_sensitivity import BENEFITS, design_policy
from .common import EFFORT_MARGIN, TARGET, TOL, write_csv


def check_close(label, actual, expected):
    if not isclose(actual, expected, rel_tol=0, abs_tol=TOL):
        raise RuntimeError(f"{label}: {actual} differs from {expected}")


def normalized_targets():
    rows = []
    for share in (Fraction(4, 5), Fraction(9, 10)):
        for v in BENEFITS:
            game = ThresholdGame(2, (1,) * 3, (v,) * 3)
            target = share * (3 * v - 2)
            budgets = budget_comparison(target, v)
            counts = recipient_floors(3, 2, v).counts(float(target))
            row = dict(
                v=float(v), share=float(share), target=float(target), gap=budgets.extra_payout
            )
            for i, (label, cost, key) in enumerate(
                (
                    ("nash", budgets.nash_payout_infimum, "analytic_nash_welfare"),
                    ("cce", budgets.cce_payout_infimum, "lp_cce_lower_bound"),
                )
            ):
                policy = design_policy(game, cost)
                if policy[key] < float(target) - TOL or policy["recipients"] != counts[i]:
                    raise RuntimeError(f"Failed normalized comparison: {label}, {target}, {v}")
                row.update(
                    {
                        label + "_infimum": cost,
                        label + "_fewest": counts[i],
                        label + "_payout": policy["payout"],
                        label + "_floor": policy[key],
                    }
                )
            rows.append(row)
    return rows


def quota_windows():
    """Independent mixed-support enumeration and the full CCE LP, up to n=8."""
    rows = []
    for n in range(3, 9):
        for q in range(2, n):
            for v in (1.5, 2.0, 2.5, 3.0, 4.0):
                game = ThresholdGame(q, (1,) * n, (v,) * n)
                b = (1 + EFFORT_MARGIN,) * (q - 1) + (0.0,) * (n - q + 1)
                floors = recipient_floors(n, q, v)
                nash = volunteer_nash_floor(game, b)
                lp = evaluate_policy(game, b, 0.0)
                check_close("Nash floor", nash, floors.nash)
                check_close("CCE floor", lp.worst_welfare, floors.cce)
                check_close("CCE dual", lp.dual_lower_bound, floors.cce)
                rows.append(
                    dict(
                        n=n,
                        q=q,
                        v=v,
                        m=n - q + 1,
                        maximum=floors.maximum,
                        nash_floor=floors.nash,
                        cce_floor=floors.cce,
                        window=floors.window,
                        normalized_window=floors.window / floors.maximum,
                        nash_enumeration=nash,
                        cce_lp=lp.worst_welfare,
                        cce_dual=lp.dual_lower_bound,
                    )
                )
    return rows


def policy_row(name, game, bonuses, target):
    lp = evaluate_policy(game, bonuses, 0.0)
    nash = volunteer_nash_floor(game, bonuses)
    return dict(
        case=name,
        costs=json.dumps(game.costs),
        benefits=json.dumps(game.benefits),
        quota=game.threshold,
        target=target,
        bonuses=json.dumps(bonuses),
        recipients=sum(b > 0 for b in bonuses),
        payout=lp.max_payout,
        nash_floor=nash,
        cce_floor=lp.worst_welfare,
        cce_dual=lp.dual_lower_bound,
        nash_pass=nash >= target - TOL,
        cce_pass=lp.dual_lower_bound >= target - TOL,
        witness=json.dumps({a: p for a, p in lp.outcome_probabilities.items() if p > 0}),
    )


def worker_comparisons():
    """Compare all single offers with selected two-recipient policies."""
    rows, summary = [], []
    cases = [
        ("original", THREE_PLAYER_GAME, TARGET, (1 / 7,)),
        ("costs", ThresholdGame(2, (0.75, 1, 1.25), (2,) * 3), TARGET, (0.1, 7 / 37)),
        ("benefits", ThresholdGame(2, (1,) * 3, (1.5, 2, 2.5)), TARGET, ()),
        ("four", ThresholdGame(2, (1,) * 4, (2,) * 4), 3.25, (1 / 23,)),
    ]
    for name, game, target, supplements in cases:
        n, q = len(game.costs), game.threshold
        singles = []
        for subset in combinations(range(n), q - 1):
            bonuses = tuple(
                c + EFFORT_MARGIN if i in subset else 0.0 for i, c in enumerate(game.costs)
            )
            singles.append(policy_row(name, game, bonuses, target))
        rows.extend(singles)
        extra = []
        for supplement in supplements:
            bonuses = (game.costs[0] + EFFORT_MARGIN, supplement) + (0.0,) * (n - 2)
            extra.append(policy_row(name, game, bonuses, target))
        rows.extend(extra)
        comparison = dict(
            case=name, target=target, maximum=sum(game.benefits) - sum(sorted(game.costs)[:q])
        )
        for label in ("nash", "cce"):
            best = max(r[label + "_floor"] for r in singles)
            feasible = [r for r in singles + extra if r[label + "_pass"]]
            if not feasible:
                raise RuntimeError(f"No witness for {label} in {name}")
            comparison[label + "_best_single"] = best
            comparison[label + "_fewest"] = min(r["recipients"] for r in feasible)
        summary.append(comparison)
    return rows, summary


def benefit_spread(d):
    """Evaluate all single recipients and the candidate supplement at spread d."""
    d = Fraction(1, 3) if d == 1 / 3 else Fraction(d)
    if not 0 <= d < 1:
        raise ValueError("Require 0 <= d < 1 for strict volunteer incentives.")
    game = ThresholdGame(2, (1,) * 3, (2 - d, 2, 2 + d))
    gap = max(Fraction(0), (1 - 3 * d) / 7)
    row = dict(
        spread_exact=str(d),
        spread=float(d),
        target=TARGET,
        gap_exact=str(gap),
        gap=float(gap),
        nash_infimum=1.0,
        cce_infimum=float(1 + gap),
        nash_fewest=1,
        cce_fewest=1 + int(gap > 0),
    )
    errors = []

    def evaluate(forced, supplement=0.0, share=0.0):
        """Share goes to the lower-indexed of the two backups."""
        b = [0.0] * 3
        i, j = [k for k in range(3) if k != forced]
        b[forced] = 1 + EFFORT_MARGIN
        b[i], b[j] = float(share * supplement), float((1 - share) * supplement)
        lp = evaluate_policy(game, b, 0.0)
        # On this restricted range R <= 13/3 when d<1/3 and R<5 otherwise.
        R = game.benefits[i] / (1 - b[i]) + game.benefits[j] / (1 - b[j])
        predicted = 4 - 5 / (R - 1)
        errors.extend((abs(lp.worst_welfare - predicted), abs(lp.dual_lower_bound - predicted)))
        return lp

    for k, name in enumerate("ABC"):
        single = evaluate(k)
        row["single_nash_" + name] = volunteer_nash_floor(game, single.bonuses)
        row["single_cce_" + name] = single.worst_welfare

    errors.append(abs(row["single_nash_A"] - (4 - float((6 + d) / (4 + 2 * d)))))
    best = max(row["single_cce_" + name] for name in "ABC")
    errors.append(abs(best - row["single_cce_A"]))
    if (
        row["single_nash_A"] < TARGET - TOL
        or (gap == 0 and best < TARGET - TOL)
        or (gap > 0 and best > TARGET + TOL)
    ):
        raise RuntimeError(f"Single-recipient mismatch at d={d}")

    # A always works. Pay the supplement to C, the higher-value backup.
    opt = evaluate(0, gap)
    if opt.dual_lower_bound < TARGET - TOL:
        raise RuntimeError(f"Insufficient welfare at d={d}")
    row.update(
        bonuses=json.dumps(opt.bonuses),
        payout=opt.max_payout,
        worst_welfare=opt.worst_welfare,
        welfare_dual=opt.dual_lower_bound,
        split_checks=0,
        best_at_gap="",
        best_at_99pct="",
    )
    if gap:
        for fraction, key in ((1, "best_at_gap"), (Fraction(99, 100), "best_at_99pct")):
            floors = [
                evaluate(k, fraction * gap, Fraction(j, 10)).worst_welfare
                for k in range(3)
                for j in range(11)
            ]
            row[key] = max(floors)
            row["split_checks"] += len(floors)
        errors.append(abs(row["best_at_gap"] - TARGET))
        if row["best_at_99pct"] > TARGET + TOL or (
            gap > 1e-5 and row["best_at_99pct"] >= TARGET - TOL
        ):
            raise RuntimeError(f"A smaller supplement met the target at d={d}")
    row["max_error"] = max(errors)
    if row["max_error"] > TOL:
        raise RuntimeError(f"LP or Nash disagreement at d={d}")
    return row


def spread_sweep():
    grid = {Fraction(k, 100) for k in range(100)} | {Fraction(1, 3)}
    return [benefit_spread(d) for d in sorted(grid)]


def run(output: Path):
    output.mkdir(exist_ok=True, parents=True)
    normalized = normalized_targets()
    quotas = quota_windows()
    policies, comparisons = worker_comparisons()
    spreads = spread_sweep()
    for name, rows in (
        ("normalized_targets", normalized),
        ("quota_windows", quotas),
        ("policies", policies),
        ("worker_comparisons", comparisons),
        ("benefit_spread", spreads),
    ):
        write_csv(output / f"{name}.csv", rows)
    print(
        f"Checked {len(normalized)} normalized targets, {len(quotas)} games and "
        f"{len(policies)} policies.",
        flush=True,
    )
    checks = sum(s["split_checks"] for s in spreads)
    print(f"Checked {len(spreads)} benefit spreads and {checks} allocations.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/recipients"))
    run(parser.parse_args().output)
