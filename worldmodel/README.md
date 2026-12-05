# Occupancy world model

Learned prior over hidden obstacles for the decision-aware active-perception
planner (paper Sec. IV, "Learned Occupancy World Model").

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r worldmodel/requirements.txt
```

## Train and evaluate

From the repository root:

```bash
.venv/bin/python -m worldmodel.train --out runs/default
```

Quick check that everything runs (about 20 s):

```bash
.venv/bin/python -m worldmodel.train --out runs/smoke --n-train 400 --n-val 100 --n-test 100 --epochs 2
```

Outputs in `--out`:

| File | What it is |
|---|---|
| `wm.pt` | Checkpoint: weights, fitted temperature, simulator config |
| `metrics.json` | Cell-level and route-level Brier / NLL / ECE on held-out maps |
| `tables.tex` | LaTeX table rows for the paper |
| `reliability.png` | Reliability diagram: fixed prior vs. raw vs. calibrated model |
| `temperature_sweep.json` | Route-level metrics when the model is made over- or underconfident |

## Files

| File | Contents |
|---|---|
| `sim.py` | Procedural multi-route maps (known walls, uncertain obstacles), 360° ray casting, exact Bayes route posterior used for the fixed-prior and oracle baselines |
| `model.py` | 3-level U-Net (about 480k parameters) |
| `train.py` | Data generation, training, temperature scaling, evaluation |
| `prior.py` | Interface for the POMDP planner |

## Using it from the planner

```python
from worldmodel.prior import WorldModelPrior, route_prior
from worldmodel.sim import route_slices

wm = WorldModelPrior.load("runs/default/wm.pt")            # extra_temperature=tau for the miscalibration test
probs = wm.predict_cells(walls, obs_free, obs_occ)          # HxW bool arrays in, HxW P(obstacle) out
p_blocked = route_prior(probs, route_slices(row, width, col0, col1), mode="mass")
```

`p_blocked` replaces the fixed blockage probability in the POMDP's initial
belief. After that, the planner's own observation model updates the belief as
usual.

If the planner's grid is not 48×48, the model still runs (it is fully
convolutional and pads to a multiple of 8). It was trained only on this
simulator's map distribution, though, so retrain on the planner's maps if they
look different.

## Baselines in the evaluation

- **Fixed prior:** one blockage probability (the training-set average) for every route, updated with exact Bayes on which corridor cells were seen free.
- **Oracle prior:** the simulator's true per-route blockage probability, with the same exact Bayes update. No prior can do better than this.
- **World model:** route probability from the learned cell probabilities. `mass` divides the summed slice probabilities by the mean obstacle length. `indep` treats slices as independent. `max` takes the largest slice probability.

## Reproducing the paper's results

From the repository root (after `sh worldmodel/run_all.sh` has trained every checkpoint):

```bash
.venv/bin/python -m worldmodel.experiments --out results
.venv/bin/python -m worldmodel.bridge --out results --n-maps 2000
.venv/bin/python -m worldmodel.bridge_look --out results --n-maps 2000
.venv/bin/python -m worldmodel.revision --out results
.venv/bin/python -m worldmodel.lookhead --out results
.venv/bin/python -m worldmodel.context --out results   # needs runs/zone_seed{0,1,2}
.venv/bin/python -m worldmodel.sweep --out results     # needs runs/zone_e{0,1,2}_seed0
.venv/bin/python -m worldmodel.fig_example --out results/figs --map 33
```

| Script | Paper | Output |
|---|---|---|
| `experiments.py` | Tables I–II, Fig. 1: route prediction with bootstrap CIs, three seeds, logistic baseline, training-set size, distribution shift, miscalibration, latency | `results/experiments.json`, `results/figs/*.pdf` |
| `bridge.py` | Matched-noise planning results and pruning (Sec. VI): runs Aytan's unmodified `planner_aytan/iteration5.py` and `iteration6.py` on generated maps with fixed, world-model and oracle priors | `results/bridge.json` |
| `bridge_look.py` | Same planner with looks executed as ray casts, and the world model also predicting what each look reveals; reveal-rate check | `results/bridge_look.json` |
| `revision.py` | Table III (planning controls: logistic prior, analytic look model, all WM seeds), collision-cost sweep, cold-cache timing, estimator ablation on the main set (Table I lower block), obstacle-length shift (Table II) | `results/revision.json` |
| `lookhead.py` | Learned action-conditioned look head (Sec. IV-D, row E of Table III) | `results/lookhead.json` |
| `context.py` | Context (damage-zone) generator, `SimConfig(zone=True)`: prediction and planning vs. logistic and engineered-context priors (Sec. VI, When Context Is Important) | `results/context.json` |
| `sweep.py` | Context-strength sweep $e \in \{0,1,2,4\}$ with a true-proximity logistic upper bound | `results/sweep.json` |
| `fig_example.py` | Example held-out map (Fig. 1) | `results/figs/example_map.pdf` |

`planner_aytan/` is a copy of her code; `SOURCE.txt` records the commit. The
bridge sets her module's map tables (viewpoints, routes, sensor accuracy,
prior) for each generated map and calls her solver unchanged.
