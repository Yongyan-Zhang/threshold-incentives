"""Sweep common benefits in the exact Nash versus zero-regret comparison."""

import argparse
from fractions import Fraction
from math import isclose
from pathlib import Path

from threshold_incentives.model import ThresholdGame, evaluate_policy
from threshold_incentives.zero_regret import budget_comparison, welfare_floors_when_first_works

from .common import EFFORT_MARGIN, TOL, policy_near_infimum, write_csv

BENEFITS = tuple(Fraction(i, 2) for i in range(4, 9))
DEFAULT_OUTPUT = Path("results/benefit_sensitivity")


def loss_grid(v: Fraction) -> dict[Fraction, str]:
    """One row per distinct loss, including all four analytical breakpoints."""
    v = Fraction(v)
    grid = {Fraction(i, 100): "" for i in range(10, 201)}
    grid.update(
        {
            1 - 1 / v: "budget_two_boundary",
            Fraction(1): "gap_opens",
            1 + 1 / v: "peak",
            (3 * v - 1) / (2 * v - 1): "gap_closes",
        }
    )
    return dict(sorted(grid.items()))


def checked_policy(game, bonuses, nash_floor, cce_floor):
    lp = evaluate_policy(game, bonuses, 0)
    if abs(lp.worst_welfare - cce_floor) > TOL:
        raise RuntimeError(f"CCE formula and LP differ for {game}, bonuses {bonuses}")
    witness = lp.outcome_probabilities
    return {
        "bonus_a": bonuses[0],
        "bonus_b": bonuses[1],
        "bonus_c": bonuses[2],
        "recipients": sum(b > 0 for b in bonuses),
        "payout": lp.max_payout,
        "analytic_nash_welfare": nash_floor,
        "lp_cce_welfare": lp.worst_welfare,
        "lp_cce_lower_bound": lp.dual_lower_bound,
        "lp_failure_probability": sum(
            p for a, p in witness.items() if a.count("1") < game.threshold
        ),
        "lp_excess_effort_probability": sum(
            p for a, p in witness.items() if a.count("1") > game.threshold
        ),
    }


def design_policy(game, infimum):
    bonuses = policy_near_infimum(infimum)
    v = game.benefits[0]
    if infimum == 2:
        floors = (3 * v - 2, 3 * v - 2)
    else:
        floors = welfare_floors_when_first_works(*bonuses[1:], v)
    return checked_policy(game, bonuses, *floors)


def check_allocations(game):
    """Check arbitrary splits against the LP and against concentrating the same sum."""
    v = game.benefits[0]
    count = 0
    max_error = 0.0
    for i in range(1, 20):
        total = i / 20
        best_nash, best_cce = welfare_floors_when_first_works(total, 0, v)
        for j in range(11):
            b, c = total * j / 10, total * (10 - j) / 10
            nash, cce = welfare_floors_when_first_works(b, c, v)
            lp = evaluate_policy(game, (1 + EFFORT_MARGIN, b, c), 0)
            error = abs(lp.worst_welfare - cce)
            if error > TOL or nash > best_nash + TOL or lp.worst_welfare > best_cce + TOL:
                raise RuntimeError(f"Allocation check failed at v={v}, b={b}, c={c}")
            max_error = max(max_error, error)
            count += 1
    return count, max_error


def study_benefit(v):
    v = Fraction(v)
    maximum = 3 * v - 2
    game = ThresholdGame(2, (1,) * 3, (v,) * 3)
    rows = []
    for loss, breakpoint in loss_grid(v).items():
        target = maximum - loss
        comparison = budget_comparison(target, v)
        nash = design_policy(game, comparison.nash_payout_infimum)
        cce = design_policy(game, comparison.cce_payout_infimum)
        if min(nash["analytic_nash_welfare"], cce["lp_cce_lower_bound"]) < float(target) - TOL:
            raise RuntimeError(f"Design misses its welfare target at v={v}, loss={loss}")
        rows.append(
            {
                "benefit": float(v),
                "allowed_loss": float(loss),
                "allowed_loss_exact": str(loss),
                "breakpoint": breakpoint,
                "welfare_target": float(target),
                "nash_payout_infimum": comparison.nash_payout_infimum,
                "cce_payout_infimum": comparison.cce_payout_infimum,
                "budget_gap": comparison.extra_payout,
                "relative_gap": comparison.extra_payout / comparison.nash_payout_infimum,
                **{f"nash_{k}": value for k, value in nash.items()},
                **{f"cce_{k}": value for k, value in cce.items()},
            }
        )

    peak = max(rows, key=lambda r: r["budget_gap"])
    fixed = next(r for r in rows if r["allowed_loss_exact"] == "3/2")
    peak_gap = (v - 1) ** 2 / (2 * v**2 - v + 1)
    fixed_gap = 1 / (3 * v + 1)
    if (
        peak["breakpoint"] != "peak"
        or not isclose(peak["budget_gap"], peak_gap, abs_tol=TOL)
        or not isclose(fixed["budget_gap"], fixed_gap, abs_tol=TOL)
    ):
        raise RuntimeError(f"Observed gap disagrees with the analytical prediction at v={v}")

    count, max_error = check_allocations(game)
    summary = {
        "benefit": float(v),
        "target_count": len(rows),
        "effort_margin": EFFORT_MARGIN,
        "peak_loss_exact": peak["allowed_loss_exact"],
        "peak_target_exact": str(maximum - Fraction(peak["allowed_loss_exact"])),
        "peak_gap_exact": str(peak_gap),
        "peak_budget_gap": peak["budget_gap"],
        "fixed_loss_1_50_gap_exact": str(fixed_gap),
        "fixed_loss_1_50_gap": fixed["budget_gap"],
        "allocation_lp_checks": count,
        "max_allocation_lp_formula_error": max_error,
    }
    baselines = [
        {"policy": "zero_bonus", **checked_policy(game, (0, 0, 0), 0, 0)},
        {"policy": "one_recipient", **design_policy(game, 1)},
    ]
    return rows, summary, [dict(benefit=float(v), threshold=2, **r) for r in baselines]


def plot_gaps(rows, summaries, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (curves, trends) = plt.subplots(
        1,
        2,
        figsize=(10.8, 4.3),
        gridspec_kw={"width_ratios": [1.6, 1]},
        sharey=True,
        layout="constrained",
    )
    colors = ["#006952", "#4589aa", "#c2692c", "#735591", "#303d59"]
    curves.axvline(1.5, color="#929894", linewidth=1, linestyle=":")
    for summary, color in zip(summaries, colors):
        v = summary["benefit"]
        points = [r for r in rows if r["benefit"] == v]
        curves.plot(
            [r["allowed_loss"] for r in points],
            [r["budget_gap"] for r in points],
            color=color,
            lw=2,
            label=f"v = {v:g}",
        )
        curves.scatter(
            float(Fraction(summary["peak_loss_exact"])),
            summary["peak_budget_gap"],
            s=25,
            color=color,
            zorder=3,
        )
    curves.set(
        xlabel="Allowed welfare loss  Δ = (3v − 2) − τ",
        ylabel="Gap between budget infima  (CCE − Nash)",
        xlim=(0.1, 2),
        xticks=[0.1, 0.5, 1, 1.25, 1.5, 1.75, 2],
        title="Gap across welfare targets",
    )
    curves.legend(frameon=False, loc="upper left")
    benefits = [r["benefit"] for r in summaries]
    for column, label, color, marker in [
        ("peak_budget_gap", "Peak over targets", "#006952", "o"),
        ("fixed_loss_1_50_gap", "At loss 1.50", "#ad5427", "s"),
    ]:
        trends.plot(
            benefits, [r[column] for r in summaries], marker=marker, lw=2, color=color, label=label
        )
    trends.set(xlabel="Common benefit  v", xticks=benefits, title="Peak and fixed-loss comparisons")
    trends.legend(frameon=False, loc="lower left")
    for ax in (curves, trends):
        ax.set_ylim(-0.012, 0.335)
        ax.grid(axis="y", color="#dce2df", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(output):
    sweep, summaries, baselines = [], [], []
    for v in BENEFITS:
        rows, summary, baseline_rows = study_benefit(v)
        sweep.extend(rows)
        summaries.append(summary)
        baselines.extend(baseline_rows)

    control = ThresholdGame(3, (1,) * 3, (2,) * 3)
    for name, infimum, floor in [("one_recipient", 1, -1), ("two_recipients", 2, 3)]:
        policy = policy_near_infimum(infimum)
        baselines.append(
            {
                "benefit": 2,
                "threshold": 3,
                "policy": name,
                **checked_policy(control, policy, floor, floor),
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "welfare_loss_sweep.csv", sweep)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "baseline_policies.csv", baselines)
    plot_gaps(sweep, summaries, output / "budget_gap.png")
    print(
        f"Checked both designs at {len(sweep)} targets, "
        f"{sum(r['allocation_lp_checks'] for r in summaries)} allocations and {len(baselines)} baselines."
    )
    for r in summaries:
        print(
            f"v={r['benefit']:g}  peak={r['peak_gap_exact']} at target {r['peak_target_exact']}  "
            f"gap at loss 1.50={r['fixed_loss_1_50_gap_exact']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    run(parser.parse_args().output)
