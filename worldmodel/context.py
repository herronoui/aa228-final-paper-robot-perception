"""Context ("damage-zone") distribution: does learning matter when blockage
depends on map-level structure that per-route hand features miss?

    python -m worldmodel.train --zone --out runs/zone_seed{0,1,2} --seed {0,1,2}
    python -m worldmodel.context --out results

A latent zone row z is drawn per map (sim.SimConfig.zone). Corridors near z are
more likely blocked and to show debris; rubble is scattered in the start area
around z. Baselines:
  fixed        constant prior (training mean) + exact Bayes update
  logistic     the paper's hand features (width, debris seen at the mouth)
  logistic+ctx adds an engineered context feature: log(1 + observed obstacle
               cells in the start area within +-zone_sd rows of the corridor)
  wm           U-Net trained on zone maps (3 seeds)
  wm_main      U-Net trained on the main distribution (no retraining)
  oracle       true generator prior + exact Bayes update
Planning uses the same ray-cast POMDP evaluation as revision.py.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .experiments import (EVAL_SEED, FIT_SEED, SEED_RUNS, debris_seen, fit_logistic, make_set,
                          predict_all, route_table, score, gap_closed)
from .revision import BL, paired, prep_maps, run, summ
from .sim import SimConfig, bayes_route_posterior

ZONE_RUNS = {0: "runs/zone_seed0", 1: "runs/zone_seed1", 2: "runs/zone_seed2"}


def ctx_feature(ep, r, sd):
    mid = r["row"] + (r["width"] - 1) / 2
    H = ep["walls"].shape[0]
    rows = slice(max(1, int(np.floor(mid - sd))), min(H - 1, int(np.ceil(mid + sd)) + 1))
    return np.log1p(ep["obs_occ"][rows, 1:ep["start_w"] + 1].sum())


def feats(ep, r, sd, ctx):
    f = [1.0, r["width"], debris_seen(ep, r)]
    return np.array(f + [ctx_feature(ep, r, sd)] if ctx else f)


def fit(cfg, n=3000):
    eps = make_set(n, FIT_SEED, cfg)
    y = np.array([float(r["blocked"]) for ep in eps for r in ep["routes"]])
    W = {c: fit_logistic(np.array([feats(ep, r, cfg.zone_sd, c) for ep in eps for r in ep["routes"]]), y)
         for c in (False, True)}
    return float(y.mean()), W[False], W[True]


def add_ctx(rows, eps, cfg, w):
    j = 0
    for ep in eps:
        for r in ep["routes"]:
            p = float(1 / (1 + np.exp(-feats(ep, r, cfg.zone_sd, True) @ w)))
            rows[j]["logistic_ctx"] = bayes_route_posterior(p, r["row"], r["width"], r["col0"], r["col1"],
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
    cfg = SimConfig(zone=True)
    fixed_p, w_log, w_ctx = fit(cfg)
    R = dict(config=dict(zone_sd=cfg.zone_sd, zone_a=cfg.zone_a, zone_c=cfg.zone_c, zone_e=cfg.zone_e,
                         zone_rubble=cfg.zone_rubble), logistic_w=w_log.tolist(), logistic_ctx_w=w_ctx.tolist())

    # ---------------- prediction quality (same seed as Table I, zone generator)
    eps = make_set(args.n_eval, EVAL_SEED, cfg)
    learned = {f"wm{s}": predict_all(f"{d}/wm.pt", eps) for s, d in ZONE_RUNS.items()}
    learned["wm_main"] = predict_all(SEED_RUNS[0] + "/wm.pt", eps)
    rows = add_ctx(route_table(eps, cfg, fixed_p, w_log, learned), eps, cfg, w_ctx)
    keys = ["fixed", "logistic", "logistic_ctx", "wm0", "wm1", "wm2", "wm_main", "oracle"]
    s_log = score(rows, keys, ref="logistic")
    s_ctx = score(rows, keys, ref="logistic_ctx")
    pred = dict(n_routes=s_log["n_routes"], n_maps=s_log["n_maps"])
    for k in keys:
        pred[k] = dict(brier=s_log[k]["brier"], nll=s_log[k]["nll"], ece=s_log[k]["ece"],
                       d_brier_vs_logistic=s_log[k]["d_brier"], d_nll_vs_logistic=s_log[k]["d_nll"],
                       d_brier_vs_logistic_ctx=s_ctx[k]["d_brier"], d_nll_vs_logistic_ctx=s_ctx[k]["d_nll"],
                       gap_closed=gap_closed(s_log, k))
    b = [pred[f"wm{s}"]["brier"]["mean"] for s in ZONE_RUNS]
    pred["wm_seed_brier_mean_std"] = [float(np.mean(b)), float(np.std(b, ddof=1))]
    R["prediction"] = pred
    print(f"prediction done ({time.time() - t0:.0f}s)")
    for k in keys:
        v = pred[k]
        print(f"  {k:13s} brier {v['brier']['mean']:.4f} nll {v['nll']['mean']:.4f} ece {v['ece']:.3f} "
              f"dB-log {v['d_brier_vs_logistic']['mean']:+.4f} [{v['d_brier_vs_logistic']['lo']:+.4f},"
              f"{v['d_brier_vs_logistic']['hi']:+.4f}] dB-ctx {v['d_brier_vs_logistic_ctx']['mean']:+.4f} "
              f"[{v['d_brier_vs_logistic_ctx']['lo']:+.4f},{v['d_brier_vs_logistic_ctx']['hi']:+.4f}]")

    # ---------------- planning (ray-cast looks, same evaluation as revision.py)
    eps = make_set(args.n_maps, EVAL_SEED, cfg)
    Ps = {s: predict_all(f"{d}/wm.pt", eps) for s, d in ZONE_RUNS.items()}
    rows = add_ctx(route_table(eps, cfg, fixed_p, w_log, {f"wm{s}": P for s, P in Ps.items()}), eps, cfg, w_ctx)
    by_map = {}
    for r in rows:
        by_map.setdefault(r["map"], []).append(r)
    prep = prep_maps(eps, Ps, cfg)
    conds = {"fixed+hand": ("fixed", "hand"), "fixed+an": ("fixed", "an"), "logistic+an": ("logistic", "an"),
             "logistic_ctx+an": ("logistic_ctx", "an"), "wm+hand": ("wm0", "hand"), "wm+an": ("wm0", "an"),
             "wm+wm": ("wm0", "wm0"), "wm1+wm1": ("wm1", "wm1"), "wm2+wm2": ("wm2", "wm2"),
             "oracle+an": ("oracle", "an")}
    plan = {}
    for H in (2, 3):
        raw, res = {}, {}
        for name, (pk, lk) in conds.items():
            raw[name] = run(eps, prep, by_map, pk, lk, H, "pomdp")
            res[name] = summ(raw[name])
            res[name]["d_vs_fixed+hand"] = paired(raw[name], raw["fixed+hand"])
        P = lambda a, b_: paired(raw[a], raw[b_])
        res["pairs"] = {"wm+wm - logistic+an": P("wm+wm", "logistic+an"),
                        "wm+wm - logistic_ctx+an": P("wm+wm", "logistic_ctx+an"),
                        "wm+an - logistic+an": P("wm+an", "logistic+an"),
                        "wm+an - logistic_ctx+an": P("wm+an", "logistic_ctx+an"),
                        "wm+wm - wm+an": P("wm+wm", "wm+an"),
                        "logistic_ctx+an - logistic+an": P("logistic_ctx+an", "logistic+an"),
                        "crash: wm+wm - logistic+an": paired(raw["wm+wm"], raw["logistic+an"], "crash")}
        sc = [res[c]["cost"]["mean"] for c in ("wm+wm", "wm1+wm1", "wm2+wm2")]
        res["wm_seed_cost_mean_std"] = [float(np.mean(sc)), float(np.std(sc, ddof=1))]
        plan[f"H{H}"] = res
        print(f"H={H} planning done ({time.time() - t0:.0f}s)")
        for name in conds:
            d = res[name]
            print(f"  {name:16s} cost {d['cost']['mean']:.3f} d {d['d_vs_fixed+hand']['mean']:+.3f} "
                  f"[{d['d_vs_fixed+hand']['lo']:+.3f},{d['d_vs_fixed+hand']['hi']:+.3f}] "
                  f"crash {d['crash']['mean']:.3f} looks {d['senses']['mean']:.2f}")
        for k, v in res["pairs"].items():
            print(f"  {k:32s} {v['mean']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}]")
    R["planning"] = plan
    R["runtime_s"] = time.time() - t0
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "context.json").write_text(json.dumps(R, indent=2))
    print(f"wrote {out}/context.json ({R['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
