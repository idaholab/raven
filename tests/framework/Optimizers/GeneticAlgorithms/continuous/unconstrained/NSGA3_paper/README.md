# NSGA-III against Deb and Jain (2014)

These files check RAVEN's NSGA-III against the paper that defines it:

> K. Deb and H. Jain, "An Evolutionary Many-Objective Optimization Algorithm Using Reference-Point-Based
> Nondominated Sorting Approach, Part I: Solving Problems With Box Constraints," IEEE Transactions on
> Evolutionary Computation 18(4), 577-601, 2014.

| File | What it is |
|---|---|
| `makeDecks.py` | Writes the benchmark decks: the four short regression decks (default), or full-length runs with `--paper --seed S`. |
| `NSGA3_DTLZ{1..4}_DebJain.xml` | Regression decks: the paper's settings, 40 generations. In the test suite with gold files. |
| `checkIGD.py` | IGD of a run as in the paper (eq. 6), next to the paper's Table III. |
| `test_nsga3_debjain_igd_pytest.py` | Suite checks that need no gold file: an IGD bound per problem, the final population on the front, and the constrained four-objective deck feasible and on the front. |

The DTLZ models are `tests/framework/AnalyticModels/optimizing/DTLZ{1..4}_model.py`. They share
`dtlzShared.py`, which also builds the paper's targets Z and computes IGD.

## Settings (paper Section V-A, Tables I-III)

| | Value |
|---|---|
| Objectives M | 3 |
| Reference points H | 91 (Das-Dennis, p = 12) |
| Population N | 92 |
| Variables n | M + k - 1, with k = 5 for DTLZ1 and k = 10 for DTLZ2-4 |
| Crossover | SBX, probability 1, eta_c = 30, each gene recombined with probability 0.5 (`<probVar>`) |
| Mutation | polynomial, probability 1/n, eta_m = 20 |
| Mating | random, N/2 independent pairs (NSGA-III's `randomMating` and pairing) |
| Generations | DTLZ1 400, DTLZ2 250, DTLZ3 1000, DTLZ4 600 |
| Metric | IGD against the 91 targeted Pareto points, on the nondominated final population |

## Running the full comparison

```
python makeDecks.py --paper --seed 1 --out runs/seed1      # repeat for more seeds
cd runs/seed1 && ../../../../../../../../raven_framework paper_DTLZ2_seed1.xml
python checkIGD.py DTLZ2 runs/seed1/paper_DTLZ2_seed1/opt_export_0.csv
```

The full runs take minutes each (DTLZ3, 1000 generations, is the longest), so they are not in the test
suite. The suite runs the 40-generation decks, which only catch a broken optimizer.

## Results

Median IGD (best - worst) at the paper's settings and generation counts. RAVEN, pymoo 0.6.1 and DEAP 1.4
all run the same problems, reference points, operators and parameters, and are scored with the same
IGD code (`checkIGD.py`). "Tie" means a two-sided Mann-Whitney test gives p >= 0.05.

| Problem | Paper (20 runs) | RAVEN | pymoo | DEAP | RAVEN vs pymoo / DEAP |
|---|---|---|---|---|---|
| DTLZ1 (10 seeds) | 1.31e-3 | 1.79e-3 (4.6e-4 - 3.9e-3) | 1.49e-3 (5.7e-4 - 3.2e-3) | 2.05e-3 (7.7e-4 - 5.8e-3) | tie / tie |
| DTLZ2 (5 seeds) | 1.36e-3 | **1.30e-3** (1.1e-3 - 1.4e-3) | 1.51e-3 (1.2e-3 - 1.9e-3) | 2.17e-3 (1.5e-3 - 3.6e-3) | tie / **better** (p = 0.008) |
| DTLZ3 (10 seeds) | 4.01e-3 | 2.77e-3 (1.0e-3 - 7.0e-3) | 2.12e-3 (9.8e-4 - 1.1e-2) | 3.59e-3 (2.3e-3 - 8.2e-3) | tie / tie |
| DTLZ4 (5 seeds) | 5.97e-4 | **2.67e-4** (2.2e-4 - 3.3e-4) | 7.99e-4 (3.7e-4 - 0.53) | 0.53 (2.9e-4 - 0.53) | **better** (p = 0.008) / **better** (p = 0.032) |

RAVEN is never significantly worse. On DTLZ4 it is the only one of the three with no collapsed run
(pymoo collapsed in 1 of 5, DEAP in 3 of 5).

pymoo note: `PM(prob=...)` is the probability per individual; the per-gene rate the paper calls 1/n is
`prob_var`, default 1/n. The comparison uses `PM(eta=20, prob=1.0)`. Passing `prob=1/n` mutates about
one individual in n and makes pymoo look 2-3x better than the paper on DTLZ2 and DTLZ4.

## What the comparison found

Three more differences from the reference implementations were found by comparing with pymoo and
DEAP and testing one change at a time (a driver built on RAVEN's own operators, 6 seeds each):

- **Normalization memory.** pymoo and DEAP keep the ideal point and the extreme points across
  generations; RAVEN recomputed them from each generation. `hyperplane` now keeps them (and saves them
  in checkpoints).
- **Balanced mating.** Drawing each parent independently leaves about a third of the population out of
  a generation's mating. Parents now come from random permutations, so every member mates equally often.
- **Tie between least-filled directions.** Deb & Jain's Algorithm 4 picks one at random; RAVEN took the
  lowest index, which fills one corner of the simplex first. `referencePoint` now picks at random
  (`referencePointDeterministic` keeps the index order).

Together they took DTLZ2 from 3.8e-3 to 1.3e-3 and DTLZ4 from 7.0e-4 (with collapses) to 2.7e-4.

Earlier fixes, found against the paper alone:

Before this check, RAVEN's NSGA-III did not reproduce the paper. Three differences from the paper's
algorithm accounted for it, measured one at a time on DTLZ2 and DTLZ4 (3 seeds each):

| Variant | DTLZ2 median IGD | DTLZ4 median IGD |
|---|---|---|
| Earlier RAVEN: SBX on every gene, 11 parents crossed in every pairing | 1.09e-2 (8x the paper) | 0.53 (collapsed) |
| SBX on each gene with probability 0.5 | 3.43e-3 (2.5x) | 0.53 (collapsed) |
| ... and N/2 independent pairs | 2.80e-3 (2.1x) | 4.50e-4 (0.8x) |
| Paper, median of 20 runs | 1.357e-3 | 5.970e-4 |

- **SBX per gene.** Deb's reference SBX (and pymoo's) recombines each gene with probability 0.5; RAVEN's
  recombined every gene, which with 12 variables gives far more disruptive children. `<probVar>` now
  sets it. Its default stays 1.0 so other GA results do not change.
- **Pairing.** RAVEN's GA draws ceil((1 + sqrt(1 + 4N)) / 2) parents and crosses every pairing of them:
  11 parents for N = 92. NSGA-III now crosses N/2 independent pairs, as the paper does. The other GAs
  keep their scheme.
- **Mating.** The NSGA-II tournament ranked NSGA-III's parents by the largest value in the crowding
  slot, which holds a perpendicular distance (smaller is better). NSGA-III now mates at random.
