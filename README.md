# Threshold incentives

How much must a planner spend on bonuses to guarantee a given level of welfare?
This code compares Nash equilibria with outcomes under bounded external regret
in threshold public goods games.

## Run

Use Python 3.10 or newer. From the repository root, run

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

For example, suppose two of three players must contribute. Each contribution
costs 1, everyone gains 2 on success, and only the first player gets a bonus.

```sh
python -m threshold_incentives evaluate --threshold 2 --costs 1 1 1 --benefits 2 2 2 --bonuses 1.001 0 0 --epsilon 0
```

The worst expected welfare is 7/3 under zero regret and 5/2 under Nash.
The command solves the welfare LP and prints the minimizing distribution.
Use `python -m threshold_incentives --help` for the other commands.

## Experiments

```sh
python -m experiments.zero_regret
python -m experiments.benefit_sensitivity
python -m experiments.recipients
python -m experiments.positive_regret
```

Each run writes to its own folder under `results/`. The first two scripts
vary welfare targets and benefits. The third varies group size, contribution
thresholds and individual payoffs. The last compares the solver bounds with
eight analytical budget minima in `results/positive_regret/solver_benchmarks.csv`.

To plot the baseline after running `experiments.zero_regret`, run
`python -m experiments.plot_zero_regret`. To check the high-target loss
formula against random games, run `python -m experiments.check_bounds`.
