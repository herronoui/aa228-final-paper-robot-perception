"""Full evaluation of the occupancy world model (paper Sec. VI-C).

Run after worldmodel/run_all.sh has trained every checkpoint:

    python -m worldmodel.experiments --out results

All models are evaluated on the same fixed evaluation sets (generator seeds
disjoint from every training/validation seed), so differences between rows are
paired. Confidence intervals are 95% cluster-bootstrap intervals that resample
whole maps (routes on one map are not independent).

Experiments
  1. Route-blockage prediction: fixed / hand-engineered logistic / world model / oracle,
     with paired bootstrap CIs on the difference to the fixed prior.
  2. Seed variability: three independently trained models (different data + init).
  3. Training-set size: 1k / 2k / 4k / 8k maps.
  4. Distribution shift: larger maps, different blockage statistics, shorter sensing range.
  5. Miscalibration: temperature scaled by tau.
  6. Decision-level evaluation: a one-step value-of-information sensing policy
     (simplified stand-in for the full POMDP planner) run with each prior.
  7. Inference latency on CPU.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .prior import WorldModelPrior, route_prior
from .sim import SimConfig, bayes_route_posterior, route_slices, sample_episode

SEED_RUNS = {0: "runs/default", 1: "runs/seed1", 2: "runs/seed2"}
SIZE_RUNS = {1000: "runs/n1000", 2000: "runs/n2000", 4000: "runs/n4000", 8000: "runs/default"}
EVAL_SEED = 990_001          # disjoint from train.py seeds (1000*s + {1,2,3})
FIT_SEED = 770_001           # maps used only to fit the fixed / logistic baselines


# ---------------------------------------------------------------- data
def make_set(n, seed, cfg):
    rng = np.random.default_rng(seed)
    return [sample_episode(rng, cfg) for _ in range(n)]


def debris_seen(ep, r):
    """Hand-engineered feature: observed obstacle cells in the debris zone at the corridor mouth."""
    row, w, sw = r["row"], r["width"], ep["start_w"]
    H = ep["walls"].shape[0]
    rows = [rr for rr in list(range(row - 3, row)) + list(range(row + w, row + w + 3)) if 1 <= rr <= H - 2]
    cols = slice(max(1, sw - 2), sw + 1)
    return float(ep["obs_occ"][rows, cols].any())


def route_features(ep, r):
    return np.array([1.0, r["width"], debris_seen(ep, r)])


def fit_logistic(X, y, iters=50, l2=1e-3):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * w
        Hm = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.eye(len(w))
        w -= np.linalg.solve(Hm, g)
    return w


def fit_baselines(cfg, n=3000):
    eps = make_set(n, FIT_SEED, cfg)
    X, y = [], []
    for ep in eps:
        for r in ep["routes"]:
            X.append(route_features(ep, r)); y.append(float(r["blocked"]))
    X, y = np.array(X), np.array(y)
    return float(y.mean()), fit_logistic(X, y)


# ---------------------------------------------------------------- predictions
def predict_all(ckpt, eps, extra_temperature=1.0):
    wm = WorldModelPrior.load(ckpt, extra_temperature=extra_temperature)
    return [wm.predict_cells(ep["walls"], ep["obs_free"], ep["obs_occ"]) for ep in eps]


def route_table(eps, cfg, fixed_p, logit_w, learned):
    """One row per route. `learned` maps a method name to per-map cell probability arrays."""
    Lbar = float(np.mean(cfg.block_len))
    rows = []
    for i, ep in enumerate(eps):
        of, oo = ep["obs_free"], ep["obs_occ"]
        for r in ep["routes"]:
            row, w, c0, c1 = r["row"], r["width"], r["col0"], r["col1"]
            post = lambda p: bayes_route_posterior(p, row, w, c0, c1, of, oo, cfg.block_len)
            p_log = float(1 / (1 + np.exp(-route_features(ep, r) @ logit_w)))
            rec = dict(map=i, blocked=float(r["blocked"]),
                       undecided=not oo[row:row + w, c0:c1 + 1].any(),
                       fixed=post(fixed_p), logistic=post(p_log), oracle=post(r["p_block"]))
            sl = route_slices(row, w, c0, c1)
            for name, P in learned.items():
                rec[name] = route_prior(P[i], sl, mode="mass", block_len=Lbar)
            rows.append(rec)
    return rows


# ---------------------------------------------------------------- metrics
def _clip(p):
    return np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)


def ece(p, y, n_bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum((b == k).mean() * abs(p[b == k].mean() - y[b == k].mean())
                     for k in range(n_bins) if (b == k).any()))


def per_route_losses(rows, key):
    p = _clip([r[key] for r in rows]); y = np.array([r["blocked"] for r in rows])
    return (p - y) ** 2, -(y * np.log(p) + (1 - y) * np.log(1 - p))


def cluster_boot(values, maps, B=2000, seed=0):
    """Mean of per-route values with a 95% CI from resampling maps."""
    values, maps = np.asarray(values, float), np.asarray(maps)
    uniq, inv = np.unique(maps, return_inverse=True)
    s = np.bincount(inv, weights=values, minlength=len(uniq))
    c = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(B, len(uniq)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    return dict(mean=float(s.sum() / c.sum()), lo=float(np.percentile(boots, 2.5)),
                hi=float(np.percentile(boots, 97.5)))


def score(rows, keys, ref="fixed"):
    """Brier / NLL / ECE with CIs, plus paired CI of the difference to `ref`."""
    und = [r for r in rows if r["undecided"]]
    maps = [r["map"] for r in und]
    out = dict(n_routes=len(und), n_maps=len(set(maps)))
    ref_b, ref_n = per_route_losses(und, ref)
    for k in keys:
        b, n = per_route_losses(und, k)
        out[k] = dict(brier=cluster_boot(b, maps), nll=cluster_boot(n, maps),
                      ece=ece([r[k] for r in und], [r["blocked"] for r in und]),
                      d_brier=cluster_boot(b - ref_b, maps), d_nll=cluster_boot(n - ref_n, maps))
    return out


def gap_closed(s, k, lo="fixed", hi="oracle", metric="brier"):
    a, b, c = s[lo][metric]["mean"], s[k][metric]["mean"], s[hi][metric]["mean"]
    return float((a - b) / (a - c)) if a != c else float("nan")


# ---------------------------------------------------------------- decisions
def decide(p, blocked, rng, q, c_look, D, budget):
    """Myopic VOI sensing, then commit to the route least likely to be blocked.

    Each look at route k returns a noisy blocked/open reading with accuracy q.
    Committing to a blocked route costs D (backtrack and detour).
    """
    p = np.array(p, float)
    looks = 0
    while looks < budget:
        cur = D * p.min()
        best, bk = 0.0, -1
        for k in range(len(p)):
            pb = q * p[k] + (1 - q) * (1 - p[k])                 # P(reading = blocked)
            hb, ho = p.copy(), p.copy()
            hb[k] = q * p[k] / pb
            ho[k] = (1 - q) * p[k] / (1 - pb)
            voi = cur - (pb * D * hb.min() + (1 - pb) * D * ho.min())
            if voi > best:
                best, bk = voi, k
        if bk < 0 or best <= c_look:
            break
        says_blocked = rng.random() < (q if blocked[bk] else 1 - q)
        pb = q * p[bk] + (1 - q) * (1 - p[bk])
        p[bk] = q * p[bk] / pb if says_blocked else (1 - q) * p[bk] / (1 - pb)
        looks += 1
    k = int(np.argmin(p))
    return looks, float(blocked[k]), looks * c_look + D * blocked[k]


def decision_eval(rows, keys, q=0.822, c_look=2.0, D=20.0, budget=6, n_rep=5):
    by_map = {}
    for r in rows:
        by_map.setdefault(r["map"], []).append(r)
    res = {k: dict(looks=[], wrong=[], cost=[], map=[]) for k in keys}
    for m, rs in by_map.items():
        blocked = np.array([r["blocked"] for r in rs])
        for rep in range(n_rep):
            for k in keys:
                rng = np.random.default_rng([m, rep])        # same sensor noise for every prior
                lk, wr, cs = decide([r[k] for r in rs], blocked, rng, q, c_look, D, budget)
                res[k]["looks"].append(lk); res[k]["wrong"].append(wr)
                res[k]["cost"].append(cs); res[k]["map"].append(m)
    out = dict(params=dict(q=q, c_look=c_look, D=D, budget=budget, n_rep=n_rep, n_maps=len(by_map)))
    ref = res["fixed"]
    for k in keys:
        mp = res[k]["map"]
        out[k] = {f: cluster_boot(res[k][f], mp) for f in ("looks", "wrong", "cost")}
        out[k]["d_cost"] = cluster_boot(np.array(res[k]["cost"]) - np.array(ref["cost"]), mp)
        out[k]["d_looks"] = cluster_boot(np.array(res[k]["looks"]) - np.array(ref["looks"]), mp)
    return out


# ---------------------------------------------------------------- figures
def reliability_figure(rows, keys, labels, path, n_bins=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    und = [r for r in rows if r["undecided"]]
    y = np.array([r["blocked"] for r in und])
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.plot([0, 1], [0, 1], ls="--", c="0.6", lw=1)
    for k, lab in zip(keys, labels):
        p = np.array([r[k] for r in und])
        b = np.minimum((p * n_bins).astype(int), n_bins - 1)
        xs, ys = [], []
        for j in range(n_bins):
            if (b == j).sum() >= 20:
                xs.append(p[b == j].mean()); ys.append(y[b == j].mean())
        ax.plot(xs, ys, marker="o", ms=3, lw=1.3, label=lab)
    ax.set_xlabel("Predicted P(route blocked)")
    ax.set_ylabel("Observed blocked frequency")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def size_figure(size_res, fixed, oracle, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns = sorted(size_res)
    m = [size_res[n]["mean"] for n in ns]
    lo = [size_res[n]["mean"] - size_res[n]["lo"] for n in ns]
    hi = [size_res[n]["hi"] - size_res[n]["mean"] for n in ns]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.errorbar(ns, m, yerr=[lo, hi], marker="o", ms=3, capsize=2, lw=1.3, label="World model")
    ax.axhline(fixed, ls="--", c="C3", lw=1, label="Fixed prior")
    ax.axhline(oracle, ls=":", c="C2", lw=1, label="Oracle prior")
    ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(ns); ax.set_xticklabels([f"{n // 1000}k" for n in ns])
    ax.set_xlabel("Training maps"); ax.set_ylabel("Route Brier score")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--n-shift", type=int, default=500)
    args = ap.parse_args()
    out = Path(args.out); (out / "figs").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    t0 = time.time()
    R = {}

    cfg = SimConfig()
    fixed_p, logit_w = fit_baselines(cfg)
    R["baselines"] = dict(fixed_p=fixed_p, logistic_w=logit_w.tolist(),
                          logistic_features=["bias", "width", "debris_seen"])
    print(f"fixed p={fixed_p:.3f}  logistic w={np.round(logit_w, 3)}")

    eps = make_set(args.n_eval, EVAL_SEED, cfg)
    print(f"eval set: {len(eps)} maps ({time.time() - t0:.0f}s)")

    # 1-2: main comparison + seeds
    learned = {f"wm_s{s}": predict_all(f"{d}/wm.pt", eps) for s, d in SEED_RUNS.items()}
    rows = route_table(eps, cfg, fixed_p, logit_w, learned)
    keys = ["fixed", "logistic", *learned, "oracle"]
    main_s = score(rows, keys)
    seed_vals = {m: [main_s[f"wm_s{s}"][m]["mean"] for s in SEED_RUNS] for m in ("brier", "nll")}
    seed_vals["ece"] = [main_s[f"wm_s{s}"]["ece"] for s in SEED_RUNS]
    seed_vals["gap_brier"] = [gap_closed(main_s, f"wm_s{s}") for s in SEED_RUNS]
    seed_vals["gap_nll"] = [gap_closed(main_s, f"wm_s{s}", metric="nll") for s in SEED_RUNS]
    R["main"] = main_s
    R["seeds"] = {k: dict(values=v, mean=float(np.mean(v)), std=float(np.std(v, ddof=1)))
                  for k, v in seed_vals.items()}
    R["gap_closed_logistic"] = gap_closed(main_s, "logistic")
    print("main done", f"({time.time() - t0:.0f}s)")
    reliability_figure(rows, ["fixed", "wm_s0", "oracle"],
                       ["Fixed prior", "World model", "Oracle prior"], out / "figs" / "route_reliability.pdf")

    # 3: training-set size (seed 0 data/init)
    size_learned = {f"wm_n{n}": (learned["wm_s0"] if n == 8000 else predict_all(f"{d}/wm.pt", eps))
                    for n, d in SIZE_RUNS.items()}
    srows = route_table(eps, cfg, fixed_p, logit_w, size_learned)
    size_s = score(srows, list(size_learned))
    R["size"] = {n: size_s[f"wm_n{n}"] for n in SIZE_RUNS}
    size_figure({n: size_s[f"wm_n{n}"]["brier"] for n in SIZE_RUNS},
                main_s["fixed"]["brier"]["mean"], main_s["oracle"]["brier"]["mean"],
                out / "figs" / "data_size.pdf")
    print("size done", f"({time.time() - t0:.0f}s)")

    # 4: distribution shift (baselines stay fitted on the training distribution)
    shifts = {
        "larger_maps_64": replace(cfg, H=64, W=64),
        "blockage_stats": replace(cfg, blk_a=0.0, blk_c=3.0),
        "short_range": replace(cfg, sensor_range=(4.0, 10.0)),
    }
    R["shift"] = {}
    for name, scfg in shifts.items():
        seps = make_set(args.n_shift, EVAL_SEED + 17, scfg)
        srows = route_table(seps, scfg, fixed_p, logit_w, {"wm": predict_all(SEED_RUNS[0] + "/wm.pt", seps)})
        s = score(srows, ["fixed", "logistic", "wm", "oracle"])
        s["gap_closed_wm"] = gap_closed(s, "wm")
        s["gap_closed_logistic"] = gap_closed(s, "logistic")
        R["shift"][name] = s
        print(f"shift {name} done ({time.time() - t0:.0f}s)")

    # 5: miscalibration
    taus = (0.5, 0.75, 1.0, 1.5, 2.0)
    tau_learned = {f"wm_tau{t}": (learned["wm_s0"] if t == 1.0 else predict_all(SEED_RUNS[0] + "/wm.pt", eps, t))
                   for t in taus}
    trows = route_table(eps, cfg, fixed_p, logit_w, tau_learned)
    tau_s = score(trows, ["fixed", *tau_learned])
    R["tau"] = {t: tau_s[f"wm_tau{t}"] for t in taus}
    print("tau done", f"({time.time() - t0:.0f}s)")

    # 6: decisions (main priors + miscalibrated models), three look costs
    for r_main, r_tau in zip(rows, trows):
        r_main.update({k: r_tau[k] for k in tau_learned})
    dkeys = ["fixed", "logistic", "wm_s0", "oracle", "wm_tau0.5", "wm_tau2.0"]
    R["decision"] = {str(c): decision_eval(rows, dkeys, c_look=c) for c in (1.0, 2.0, 4.0)}
    print("decision done", f"({time.time() - t0:.0f}s)")

    # 7: latency
    wm = WorldModelPrior.load(SEED_RUNS[0] + "/wm.pt")
    lat = {}
    for H in (48, 64):
        ep = make_set(1, 5, replace(cfg, H=H, W=H))[0]
        for _ in range(10):
            wm.predict_cells(ep["walls"], ep["obs_free"], ep["obs_occ"])
        ts = []
        for _ in range(200):
            t = time.perf_counter(); wm.predict_cells(ep["walls"], ep["obs_free"], ep["obs_occ"])
            ts.append((time.perf_counter() - t) * 1e3)
        lat[f"{H}x{H}"] = dict(median_ms=float(np.median(ts)), p95_ms=float(np.percentile(ts, 95)))
    R["latency_cpu"] = lat
    R["runtime_s"] = time.time() - t0

    (out / "experiments.json").write_text(json.dumps(R, indent=2))
    print(f"\nwrote {out}/experiments.json and figs/ in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
