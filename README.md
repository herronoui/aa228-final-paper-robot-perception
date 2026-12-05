# Learned World Models for Active Robot Perception

A robot that cannot see around corners has to decide not only where to go, but
whether a look is worth its cost. A look is only worth taking if its outcome
could change the next decision. Its value therefore depends on two predictions
about unseen space: how likely each route is to be blocked, and how likely a
look from a given viewpoint is to reveal the blockage.

This project learns both predictions from the robot's partial map with an
occupancy world model (a U-Net), and feeds them to an exact
value-of-information belief-tree planner that decides where to move and when
to look.

Team project for Stanford AA228/CS238 (Decision Making under Uncertainty).

![Example held-out map: the robot's partial view, the world model's obstacle probabilities with route priors, and the hidden truth](results/figs/example_map.png)

*A held-out map. (a) What the robot has seen from three viewpoints. (b) The
world model's obstacle probabilities on unseen cells, and the resulting
probability that each corridor is blocked. (c) The hidden truth: only the top
corridor is blocked.*

## Results

All numbers are on held-out procedurally generated maps, with 95% confidence
intervals from a map-level bootstrap.

**When blockage follows simple per-route features**, the world model matches
baselines that are given the simulator's true blockage law, without being told
which features matter.

- It closes 63 ± 4% (three seeds) of the gap between a fixed prior and the
  true blockage probabilities. A logistic prior fitted to the simulator's own
  features closes 59%.
- Inside the planner, on 2,000 maps, it lowers expected cost by 0.77 (three
  seeds) relative to a fixed prior with a hand-coded sensor model. That is 77%
  of the reduction achieved with the true blockage probabilities.

**When blockage depends on spatial context that per-route features miss** (a
hidden "damage zone" that makes nearby corridors more likely blocked), the
learned model beats hand-engineered priors.

- It closes 72 ± 2% of the gap, against 38% for the logistic prior and 49% for
  a logistic prior given an engineered context feature.
- It lowers planning cost by 0.49 (CI 0.20 to 0.80) relative to the
  engineered-context prior.
- A sweep over context strength shows the expected dose-response:

  | Context strength | Logistic | + context feature | World model |
  |---|---|---|---|
  | 0 (none) | 81% | 81% | 79% |
  | 1 | 66% | 69% | 72% |
  | 2 | 57% | 62% | 75% |
  | 4 | 38% | 49% | 73% |

  With no context, all methods tie. As context matters more, the hand-feature
  priors fall off while the world model holds steady.

**Honest limits.** Gains over a fixed prior come with more collisions (4.2% vs.
0.1%), and recover 13% of the gap to full map knowledge. All experiments are in
2D simulation with known robot pose. A prior given the true zone location, which
no robot observes, still does better than the world model, which bounds what
better context inference could add.

## Method

1. **World model.** A three-level U-Net (about 480k parameters) maps the
   robot's partial occupancy grid (walls, seen free, seen obstacle, unknown) to
   per-cell obstacle probabilities. It is trained with masked cross-entropy on
   8,000 simulated maps in about 6 minutes on a laptop GPU, and runs in 2 ms
   per map on a CPU.
2. **Route prior.** An estimator turns cell predictions into the probability
   that each corridor is blocked. It is exact under two stated conditions,
   which are checked empirically.
3. **Look model.** The share of predicted obstruction that a viewpoint can see
   gives the probability that a look from there reveals the obstacle. A learned
   action-conditioned head trained on 22,413 executed looks does not improve on
   this rule.
4. **Planner.** An exhaustive finite-horizon belief-tree search over moves,
   looks and route commitments, using the world model's two outputs.

## Repository

| Folder | Contents |
|---|---|
| [`worldmodel/`](worldmodel/) | Simulator, U-Net, training, route estimator, look models, and every evaluation script ([details](worldmodel/README.md)) |
| [`planner_aytan/`](planner_aytan/) | The belief-tree planner |
| [`results/`](results/) | All result files (JSON) and figures |

## Running it

```bash
python -m venv .venv && .venv/bin/pip install -r worldmodel/requirements.txt
.venv/bin/python -m worldmodel.train --out runs/default --seed 0
.venv/bin/python -m worldmodel.experiments --out results
```

[`worldmodel/README.md`](worldmodel/README.md) lists the command for every
result, and [`worldmodel/run_all.sh`](worldmodel/run_all.sh) trains every
checkpoint.

## Team

- **Herron Ha-Vi Nguyen**: occupancy world model, route and look estimators,
  learned look head, simulator, all world-model and planning-integration
  experiments, and figures.
- **Aytan Sadirova**: POMDP formulation and belief-tree planner, including
  pruning bounds and the single-map case study.
- **Eiman Jawwad**: literature review.
