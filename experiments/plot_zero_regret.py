"""Render the three-player figures from the recorded CSV and JSON."""

import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from .zero_regret import DEFAULT_OUTPUT

BACKGROUND = "#F8F9F4"
INK = "#162F2C"
MUTED = "#4C6861"
GREEN = "#006952"
BLUE = "#375D75"
ORANGE = "#A74425"
FIGURE_SIZE = (12.8, 7.2)


def plot_budget_curves(rows: list[dict], output: Path) -> None:
    targets = np.array([row["target"] for row in rows])
    nash = np.array([row["nash_payout_infimum"] for row in rows])
    cce = np.array([row["cce_payout_infimum"] for row in rows])
    peak = int(np.argmax(cce - nash))
    premium = Fraction(float(cce[peak] - nash[peak])).limit_denominator(100)

    figure, axis = plt.subplots(figsize=FIGURE_SIZE, facecolor=BACKGROUND)
    figure.subplots_adjust(left=0.105, right=0.95, top=0.76, bottom=0.17)
    figure.text(
        0.057,
        0.935,
        "Budget required to guarantee welfare",
        color=INK,
        fontsize=28,
        weight="bold",
        va="top",
    )
    figure.text(
        0.057,
        0.847,
        "The project needs two of three players to contribute.",
        color=MUTED,
        fontsize=15,
    )
    axis.set_facecolor(BACKGROUND)
    axis.fill_between(
        targets,
        nash,
        cce,
        where=cce - nash > 1e-10,
        interpolate=True,
        color="#F7BF9D",
        alpha=0.60,
        zorder=1,
    )
    axis.plot(targets, cce, color=GREEN, linewidth=3.0, label="All zero-regret play", zorder=2)
    axis.plot(
        targets,
        nash,
        color=BLUE,
        linewidth=2.2,
        linestyle=(0, (4, 3)),
        label="All Nash equilibria",
        zorder=3,
    )
    axis.vlines(targets[peak], nash[peak], cce[peak], color=ORANGE, linewidth=2.2, zorder=4)
    axis.scatter(
        [targets[peak]] * 2,
        [nash[peak], cce[peak]],
        c=[BLUE, GREEN],
        s=50,
        edgecolors=BACKGROUND,
        linewidths=1.1,
        zorder=5,
    )
    axis.annotate(
        f"Largest gap of {premium}\nat target {targets[peak]:.2f}",
        xy=(targets[peak], (nash[peak] + cce[peak]) / 2),
        xytext=(2.10, 1.32),
        color=ORANGE,
        fontsize=14,
        weight="bold",
        arrowprops={"arrowstyle": "-", "color": ORANGE, "linewidth": 1.25},
    )
    axis.set(
        xlim=(2, 4.03),
        ylim=(0.96, 2.06),
        xticks=[2, 2.5, 3, 3.5, 4],
        yticks=[1, 1.25, 1.5, 1.75, 2],
    )
    axis.set_xlabel("Average welfare target", fontsize=14, color=INK, labelpad=10)
    axis.set_ylabel("Bonus budget (infimum)", fontsize=14, color=INK, labelpad=10)
    axis.tick_params(axis="both", colors=INK, labelsize=12, length=0, pad=7)
    axis.grid(axis="y", color="#D8E2D8", linewidth=0.9)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#A7BEB0")
    axis.legend(loc="upper left", frameon=False, fontsize=13, labelcolor=INK)
    figure.text(
        0.057,
        0.04,
        "Contributing costs 1. Each player gets 2 if the project succeeds. "
        "Payouts approach the plotted budgets from above.",
        color=MUTED,
        fontsize=11,
    )
    figure.savefig(output, dpi=150, facecolor=BACKGROUND)
    plt.close(figure)


def draw_rounds(witness: dict, shown: int):
    rounds = witness["rounds"]
    figure = plt.figure(figsize=FIGURE_SIZE, facecolor=BACKGROUND)
    figure.text(
        0.057,
        0.935,
        "A project can fail with zero regret",
        color=INK,
        fontsize=28,
        weight="bold",
        va="top",
    )
    figure.text(
        0.057,
        0.847,
        "Only A is paid. Filled circles show who contributes.",
        color=MUTED,
        fontsize=15,
    )
    axis = figure.add_axes([0.057, 0.227, 0.888, 0.54])
    axis.set(xlim=(0, len(rounds)), ylim=(0, 1))
    axis.set_axis_off()
    axis.hlines(0.31, 0, len(rounds), colors="#B6CABC", linewidth=1)
    axis.text(
        0,
        0.245,
        "Change in B’s payoff if B always contributes",
        color=MUTED,
        fontsize=13,
        weight="bold",
        va="center",
    )

    for index, entry in enumerate(rounds[:shown]):
        center = index + 0.5
        success = entry["success"]
        if not success:
            axis.add_patch(
                Rectangle((index + 0.02, 0.34), 0.96, 0.65, color="#F9E8DB", linewidth=0)
            )
        axis.text(
            center, 0.88, f"Round {index + 1}", color=MUTED, fontsize=14, ha="center", va="center"
        )
        for team, offset in zip("ABC", (-0.24, 0, 0.24)):
            active = team in entry["contributors"]
            fill = (GREEN if team == "A" else "#214C43") if active else "#EBF0E7"
            axis.scatter(
                center + offset,
                0.665,
                s=1750,
                c=fill,
                edgecolors=fill if active else "#9BB7A9",
                linewidths=1.5,
            )
            axis.text(
                center + offset,
                0.665,
                team,
                color="white" if active else MUTED,
                fontsize=18,
                weight="bold",
                ha="center",
                va="center",
            )
        axis.text(
            center,
            0.415,
            "Success" if success else "Failure",
            color=GREEN if success else ORANGE,
            fontsize=18,
            weight="bold",
            ha="center",
            va="center",
        )
        gain = entry["team_b_gain_from_always_contributing"]
        display_gain = f"{gain:+g}" if gain else "0"
        axis.text(
            center,
            0.085,
            display_gain.replace("-", "−"),
            color=INK,
            fontsize=25,
            weight="bold",
            ha="center",
            va="center",
        )

    if shown == len(rounds):
        average_gain = sum(
            row["probability"] * row["team_b_gain_from_always_contributing"] for row in rounds
        )
        failure_probability = sum(row["probability"] for row in rounds if not row["success"])
        failure = Fraction(failure_probability).limit_denominator(30)
        takeaway = f"B’s average gain is {round(average_gain, 8):g}. The project fails in {failure} of rounds."
    else:
        subtotal = sum(row["team_b_gain_from_always_contributing"] for row in rounds[:shown])
        takeaway = f"B’s net gain across rounds shown is {subtotal:+g}."
    figure.text(0.057, 0.128, takeaway, color=GREEN, fontsize=17, weight="bold")
    figure.text(
        0.057,
        0.057,
        "The worst-case LP assigns equal weight to these rounds.",
        color=MUTED,
        fontsize=11,
    )
    return figure


def render(input_dir: Path, output: Path, animate: bool) -> None:
    with (input_dir / "welfare_budget_curves.csv").open(encoding="utf-8", newline="") as file:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]
    witness = json.loads((input_dir / "zero_regret_witness.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    plot_budget_curves(rows, output / "welfare_budget_curves.png")

    rounds = len(witness["rounds"])
    final_frame = draw_rounds(witness, rounds)
    final_frame.savefig(output / "zero_regret_rounds.png", dpi=150, facecolor=BACKGROUND)
    plt.close(final_frame)
    if animate:
        frames = []
        for shown in range(1, rounds + 1):
            figure = draw_rounds(witness, shown)
            figure.set_dpi(100)
            figure.canvas.draw()
            frames.append(Image.fromarray(np.asarray(figure.canvas.buffer_rgba())).convert("RGB"))
            plt.close(figure)
        frames[0].save(
            output / "zero_regret_rounds.gif",
            save_all=True,
            append_images=frames[1:],
            duration=[1700] * (rounds - 1) + [3200],
            loop=0,
            disposal=2,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--animate", action="store_true", help="Also render the round-by-round GIF."
    )
    args = parser.parse_args()
    render(args.input, args.output, args.animate)


if __name__ == "__main__":
    main()
