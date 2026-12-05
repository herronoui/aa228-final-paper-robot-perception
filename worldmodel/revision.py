"""Controls requested in review.

    python -m worldmodel.revision --out results

1. Planning controls (ray-cast looks, 2,000 maps, H = 2, 3): every prior
   {fixed, logistic, WM seeds 0-2, oracle} with the analytic coverage model
   (generator obstacle-length prior, no hidden state) and the WM coverage
   model, plus the hand-coded model; paired CIs.
2. Collision-cost sweep {20, 40, 100, 400}.
3. Cold-cache planning time per episode (cache cleared before each episode).
4. Route-estimator ablation and WM - logistic paired CI on the main
   evaluation set (same maps as Table I, 10-bin ECE).
5. Obstacle-length shift: test maps with obstacle lengths 1-2 and 4-6; every
   method keeps its training-time assumptions (mean length 3, Bayes update with
   lengths 2-4); the oracle uses the true generator.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import bridge as B
from . import bridge_look as BL
from .experiments import (EVAL_SEED, SEED_RUNS, cluster_boot, ece, fit_baselines, make_set,
                          per_route_losses, predict_all, route_table, gap_closed, score)
from .prior import route_prior
from .sim import SimConfig, route_slices

m = BL.m


def prep_maps(eps, Ps_by_seed, cfg):
    prep = []
    for i, ep in enumerate(eps):
        tables = B.build_tables(ep)
        cov = {f"wm{s}": {} for s in Ps_by_seed}
        cov["an"] = {}
        tl = {}
        for x, rc in tables["POSITIONS"].items():
            for k, r in enumerate(ep["routes"]):
                o = tables["OBSTACLES"][k]
                vis = BL.visible_cols(ep, rc, r) & BL.unseen_cols(ep, r)
                for s, Ps in Ps_by_seed.items():
                    cov[f"wm{s}"][x, o] = BL.coverage_wm(Ps[i], ep, r, vis) if vis.any() else 0.0
                cov["an"][x, o] = BL.coverage_oracle(ep, r, vis, cfg.block_len) if vis.any() else 0.0
                tl[x, k] = BL.look_truth(ep, rc, r) if vis.any() else False
        prep.append((tables, cov, tl))
    return prep


def run(eps, prep, by_map, prior_key, look, H, pol, crash=40.0):
    m.CRASH = crash
    out = []
    for i, ep in enumerate(eps):
        tables, cov, tl = prep[i]
        c = None if look == "hand" else cov[look]
        BL.install_look(tables, [r[prior_key] for r in by_map[i]], "hand" if look == "hand" else "wm", c)
        out.append(BL.execute_raycast(pol, ep, tables, tl, H, 1.0, "hand" if look == "hand" else "wm", c))
    m.CRASH = 40.0
    return out


def summ(lst):
    idx = list(range(len(lst)))
    return {f: cluster_boot([d[f] for d in lst], idx) for f in ("cost", "crash", "senses", "useful", "moves")}


def paired(a, b, f="cost"):
    return cluster_boot([x[f] - y[f] for x, y in zip(a, b)], list(range(len(a))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-maps", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--n-shift", type=int, default=500)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = SimConfig()
    fixed_p, logit_w = fit_baselines(cfg)
    R = {}

    # ---------------- 4. estimator ablation + WM vs logistic on the Table I set
    eps_e = make_set(args.n_eval, EVAL_SEED, cfg)
    P0 = predict_all(SEED_RUNS[0] + "/wm.pt", eps_e)
    rows = route_table(eps_e, cfg, fixed_p, logit_w, {"wm": P0})
    Lbar = float(np.mean(cfg.block_len))
    j = 0
    for i, ep in enumerate(eps_e):
        for r in ep["routes"]:
            sl = route_slices(r["row"], r["width"], r["col0"], r["col1"])
            rows[j]["wm_max"] = route_prior(P0[i], sl, "max", Lbar)
            rows[j]["wm_indep"] = route_prior(P0[i], sl, "indep", Lbar)
            j += 1
    s = score(rows, ["fixed", "logistic", "wm", "wm_max", "wm_indep", "oracle"], ref="logistic")
    R["estimator_main_set"] = {k: (dict(brier=v["brier"], nll=v["nll"], ece=v["ece"],
                                        d_brier_vs_logistic=v["d_brier"], d_nll_vs_logistic=v["d_nll"])
                                   if isinstance(v, dict) else v) for k, v in s.items()}
    und = [r for r in rows if r["undecided"]]
    R["n_eval_maps_total"] = len(eps_e)
    R["clip_active_frac"] = float(np.mean([r["wm"] >= 1.0 for r in und]))
    print(f"estimator done ({time.time() - t0:.0f}s)")

    # ---------------- 5. obstacle-length shift
    shift = {}
    for name, bl in (("short_obstacles_1_2", (1, 2)), ("long_obstacles_4_6", (4, 6))):
        scfg = SimConfig(block_len=bl)
        seps = make_set(args.n_shift, EVAL_SEED + 31, scfg)
        Ps = predict_all(SEED_RUNS[0] + "/wm.pt", seps)
        srows = route_table(seps, cfg, fixed_p, logit_w, {"wm": Ps})       # training-time assumptions
        true_rows = route_table(seps, scfg, fixed_p, logit_w, {})          # true generator for the oracle
        for a, b in zip(srows, true_rows):
            a["oracle"] = b["oracle"]
        ss = score(srows, ["fixed", "logistic", "wm", "oracle"])
        shift[name] = dict(n_routes=ss["n_routes"],
                           **{k: dict(brier=ss[k]["brier"]["mean"], nll=ss[k]["nll"]["mean"], ece=ss[k]["ece"],
                                      d_brier_vs_fixed=ss[k]["d_brier"], d_nll_vs_fixed=ss[k]["d_nll"])
                              for k in ("fixed", "logistic", "wm", "oracle")},
                           gap_wm=gap_closed(ss, "wm"), gap_logistic=gap_closed(ss, "logistic"))
    R["length_shift"] = shift
    print(f"length shift done ({time.time() - t0:.0f}s)")

    # ---------------- 1. planning controls
    eps = make_set(args.n_maps, EVAL_SEED, cfg)
    Ps_by_seed = {s: predict_all(f"{d}/wm.pt", eps) for s, d in SEED_RUNS.items()}
    rows = route_table(eps, cfg, fixed_p, logit_w, {f"wm{s}": P for s, P in Ps_by_seed.items()})
    by_map = {}
    for r in rows:
        by_map.setdefault(r["map"], []).append(r)
    prep = prep_maps(eps, Ps_by_seed, cfg)
    print(f"planning prep done ({time.time() - t0:.0f}s)")
    conds = {"fixed+hand": ("fixed", "hand"), "fixed+an": ("fixed", "an"),
             "logistic+hand": ("logistic", "hand"), "logistic+an": ("logistic", "an"),
             "wm+hand": ("wm0", "hand"), "wm+an": ("wm0", "an"), "wm+wm": ("wm0", "wm0"),
             "wm1+wm1": ("wm1", "wm1"), "wm2+wm2": ("wm2", "wm2"),
             "logistic+wm": ("logistic", "wm0"), "oracle+an": ("oracle", "an")}
    plan = {}
    raw = {}
    for H in (2, 3):
        res = {}
        for name, (pk, lk) in conds.items():
            for pol in ("never_look", "pomdp"):
                lst = run(eps, prep, by_map, pk, lk, H, pol)
                raw[H, name, pol] = lst
                res[f"{name}/{pol}"] = summ(lst)
            res[f"{name}/pomdp"]["d_vs_never_look"] = paired(raw[H, name, "pomdp"], raw[H, name, "never_look"])
            res[f"{name}/pomdp"]["d_vs_fixed+hand"] = paired(raw[H, name, "pomdp"], raw[H, "fixed+hand", "pomdp"])
        P = lambda a, b: paired(raw[H, a, "pomdp"], raw[H, b, "pomdp"])
        res["pairs"] = {"wm+wm - wm+an": P("wm+wm", "wm+an"), "wm+an - logistic+an": P("wm+an", "logistic+an"),
                        "wm+wm - logistic+an": P("wm+wm", "logistic+an"), "wm+an - wm+hand": P("wm+an", "wm+hand"),
                        "wm+wm - wm+hand": P("wm+wm", "wm+hand"), "logistic+an - fixed+an": P("logistic+an", "fixed+an"),
                        "wm+wm - logistic+wm": P("wm+wm", "logistic+wm"),
                        "crash: wm+wm - logistic+an": paired(raw[H, "wm+wm", "pomdp"], raw[H, "logistic+an", "pomdp"], "crash"),
                        "crash: wm+wm - fixed+hand": paired(raw[H, "wm+wm", "pomdp"], raw[H, "fixed+hand", "pomdp"], "crash")}
        seeds_cost = [res[f"{c}/pomdp"]["cost"]["mean"] for c in ("wm+wm", "wm1+wm1", "wm2+wm2")]
        res["wm_seed_cost_mean_std"] = [float(np.mean(seeds_cost)), float(np.std(seeds_cost, ddof=1))]
        plan[f"H{H}"] = res
        print(f"H={H} planning done ({time.time() - t0:.0f}s)")
        for name in conds:
            d = res[f"{name}/pomdp"]
            print(f"  {name:14s} cost {d['cost']['mean']:.3f} crash {d['crash']['mean']:.3f} "
                  f"looks {d['senses']['mean']:.3f} uniq {d['useful']['mean']:.3f}")
    R["planning"] = plan

    # ---------------- 2. collision-cost sweep (H = 3)
    sweep = {}
    for c in (20.0, 40.0, 100.0, 400.0):
        sweep[str(int(c))] = {}
        for name in ("fixed+hand", "logistic+an", "wm+an", "wm+wm", "oracle+an"):
            pk, lk = conds[name]
            lst = run(eps, prep, by_map, pk, lk, 3, "pomdp", crash=c)
            sweep[str(int(c))][name] = summ(lst)
            sweep[str(int(c))][name]["_l"] = lst
        ref = sweep[str(int(c))]["fixed+hand"]["_l"]
        for name in sweep[str(int(c))]:
            sweep[str(int(c))][name]["d_vs_fixed+hand"] = paired(sweep[str(int(c))][name]["_l"], ref)
        for name in sweep[str(int(c))]:
            sweep[str(int(c))][name].pop("_l")
        print(f"sweep crash={c}: " + ", ".join(f"{n} {v['cost']['mean']:.2f}/{v['crash']['mean']:.3f}"
                                                 for n, v in sweep[str(int(c))].items()))
    R["collision_sweep"] = sweep

    # ---------------- 3. cold-cache timing
    timing = {}
    for H in (2, 3, 4):
        ms = []
        for i, ep in enumerate(eps[:500]):
            tables, cov, tl = prep[i]
            BL.install_look(tables, [r["wm0"] for r in by_map[i]], "wm", cov["wm0"])
            t = time.perf_counter()
            BL.execute_raycast("pomdp", ep, tables, tl, H, 1.0, "wm", cov["wm0"])
            ms.append((time.perf_counter() - t) * 1e3)
        timing[H] = dict(median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)))
    R["cold_timing_per_episode"] = timing
    print("timing", timing)
    m.observation_branches = BL.HAND_BRANCHES
    R["runtime_s"] = time.time() - t0
    (out / "revision.json").write_text(json.dumps(R, indent=2))
    print(f"wrote {out}/revision.json ({R['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
