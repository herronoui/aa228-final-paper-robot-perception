"""Context-strength sweep on the zone generator (dose-response).

    for e in 0 1 2; do python -m worldmodel.train --zone --zone-e $e --out runs/zone_e${e}_seed0 --seed 0; done
    python -m worldmodel.sweep --out results

For each context strength zone_e (logit shift at the zone centre), with a world
model trained on that generator (seed 0; zone_e = 4 reuses runs/zone_seed0):
Brier gap closed by each prior, and prior-only planning comparisons at H = 3
with the analytic look model for every prior. Baselines are refitted on 3,000
maps of the same generator. logistic_g is given the true zone proximity g of
each corridor: an upper bound on hand feature engineering.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .context import add_ctx, feats
from .experiments import (EVAL_SEED, FIT_SEED, debris_seen, fit_logistic, make_set, predict_all,
                          route_table, score, gap_closed)
from .revision import paired, prep_maps, run, summ
from .sim import SimConfig, bayes_route_posterior

RUNS = {0.0: "runs/zone_e0_seed0", 1.0: "runs/zone_e1_seed0", 2.0: "runs/zone_e2_seed0", 4.0: "runs/zone_seed0"}


def fit_all(cfg, n=3000):
    eps = make_set(n, FIT_SEED, cfg)
    R = [(ep, r) for ep in eps for r in ep["routes"]]
    y = np.array([float(r["blocked"]) for _, r in R])
    w_log = fit_logistic(np.array([feats(ep, r, cfg.zone_sd, False) for ep, r in R]), y)
    w_ctx = fit_logistic(np.array([feats(ep, r, cfg.zone_sd, True) for ep, r in R]), y)
    w_g = fit_logistic(np.array([[1.0, r["width"], debris_seen(ep, r), r["zone_g"]] for ep, r in R]), y)
    return float(y.mean()), w_log, w_ctx, w_g


def add_g(rows, eps, cfg, w):
    j = 0
    for ep in eps:
        for r in ep["routes"]:
            p = float(1 / (1 + np.exp(-np.array([1.0, r["width"], debris_seen(ep, r), r["zone_g"]]) @ w)))
            rows[j]["logistic_g"] = bayes_route_posterior(p, r["row"], r["width"], r["col0"], r["col1"],
                                                          ep["obs_free"], ep["obs_occ"], cfg.block_len)
            j += 1
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--n-maps", type=int, default=2000)
    args = ap.parse_args()
    t0 = time.time()
    R = {}
    keys = ["fixed", "logistic", "logistic_ctx", "logistic_g", "wm0", "oracle"]
    for e, ck in RUNS.items():
        cfg = SimConfig(zone=True, zone_e=e)
        fixed_p, w_log, w_ctx, w_g = fit_all(cfg)
        eps = make_set(args.n_eval, EVAL_SEED, cfg)
        rows = route_table(eps, cfg, fixed_p, w_log, {"wm0": predict_all(ck + "/wm.pt", eps)})
        rows = add_g(add_ctx(rows, eps, cfg, w_ctx), eps, cfg, w_g)
        s = score(rows, keys, ref="logistic_ctx")
        pred = {k: dict(brier=s[k]["brier"]["mean"], nll=s[k]["nll"]["mean"], ece=s[k]["ece"],
                        gap=gap_closed(s, k), d_brier_vs_ctx=s[k]["d_brier"], d_nll_vs_ctx=s[k]["d_nll"])
                for k in keys}
        pred["n_routes"] = s["n_routes"]
        eps = make_set(args.n_maps, EVAL_SEED, cfg)
        P = predict_all(ck + "/wm.pt", eps)
        rows = route_table(eps, cfg, fixed_p, w_log, {"wm0": P})
        rows = add_g(add_ctx(rows, eps, cfg, w_ctx), eps, cfg, w_g)
        by_map = {}
        for r in rows:
            by_map.setdefault(r["map"], []).append(r)
        prep = prep_maps(eps, {0: P}, cfg)
        raw = {k: run(eps, prep, by_map, k, "an", 3, "pomdp") for k in keys}
        raw["wm+wm"] = run(eps, prep, by_map, "wm0", "wm0", 3, "pomdp")
        plan = {k: summ(v) for k, v in raw.items()}
        plan["pairs"] = {f"wm+an - {k}+an": paired(raw["wm0"], raw[k]) for k in ("logistic", "logistic_ctx", "logistic_g")}
        plan["pairs"]["wm+wm - logistic_ctx+an"] = paired(raw["wm+wm"], raw["logistic_ctx"])
        R[str(e)] = dict(prediction=pred, planning=plan)
        print(f"zone_e={e} ({time.time() - t0:.0f}s): gap " +
              " ".join(f"{k} {pred[k]['gap']:.2f}" for k in keys) + " | " +
              " ".join(f"{k} {v['mean']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}]" for k, v in plan["pairs"].items()))
    R["runtime_s"] = time.time() - t0
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "sweep.json").write_text(json.dumps(R, indent=2))
    print(f"wrote {out}/sweep.json")


if __name__ == "__main__":
    main()
