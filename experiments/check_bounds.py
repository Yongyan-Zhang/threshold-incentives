"""Compare the high-target loss formula with the welfare LP."""

import argparse

import numpy as np

from threshold_incentives.model import ThresholdGame, evaluate_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=18660)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    exact = 0
    quotas = {}
    for _ in range(args.samples):
        players = int(rng.integers(3, 7))
        required = int(rng.integers(2, players))
        benefit = rng.uniform(1.2, 6.0)
        cap = min(1, (benefit - 1) / (players - 1))
        bonuses = rng.dirichlet(np.ones(players)) * cap * rng.uniform(0.1, 0.95)
        margins = bonuses[:required].copy()
        bonuses[:required] += 1
        epsilon = float(np.exp(rng.uniform(np.log(0.00001), np.log(0.06))))
        idle_gain = 1 - bonuses[required:]
        rho = float(max(benefit / idle_gain - 1))
        normalized_regret = epsilon / margins
        pair_mass = min(
            normalized_regret.sum() / 2, normalized_regret.sum() - normalized_regret.max()
        )
        loss = (
            np.sum(epsilon / idle_gain)
            + rho * normalized_regret.sum()
            + max(players * benefit - 2 - 2 * rho, 0) * pair_mass
        )
        game = ThresholdGame(required, (1,) * players, (benefit,) * players)
        observed = (
            players * benefit - required - evaluate_policy(game, bonuses, epsilon).worst_welfare
        )
        cutoff = (benefit - 1) / benefit
        if observed > loss + 1e-8:
            raise RuntimeError(
                f"Loss bound failed in trial for {players} workers and quota {required}"
            )
        if loss < cutoff:
            if abs(observed - loss) > 1e-8:
                raise RuntimeError(
                    f"Expected a tight bound for {players} workers and quota {required}"
                )
            exact += 1
        elif observed < cutoff - 1e-8:
            raise RuntimeError(f"High-target feasibility test failed at quota {required}")
        quotas[required] = quotas.get(required, 0) + 1
    print(f"Checked {args.samples} fixed policies, including {exact} tight high-welfare cases.")
    print(f"Counts by quota: {dict(sorted(quotas.items()))}")


if __name__ == "__main__":
    main()
