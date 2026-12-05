"""World-model-predicted look outcomes inside Aytan's planner.

    python -m worldmodel.bridge_look --out results

In bridge.py every look uses her hand-coded noisy sensor,
q = 0.5 + 0.45 exp(-d/3). Here looks are *executed* as real ray casts: from
viewpoint x, a look at route k sees the corridor cells within the robot's
sensing range and line of sight, and reports "blocked" exactly when the
blocking obstacle lies in that visible stretch. The planner must predict
that outcome. We compare three predictive models inside her unmodified
solver (we replace only the observation model it calls):

  hand    her symmetric-noise model with accuracy q(d); the reading is treated
          as a noisy blocked/free report (the deployed iteration-5 behaviour)
  wm      the occupancy world model: P(look reveals the obstacle | route blocked)
          = share of the model's per-slice obstruction mass that the viewpoint
          can see, f_wm(x, k) = sum_{j in V(x,k)} p_j / sum_{j unseen} p_j
  oracle  the same quantity computed exactly from the generator's obstacle model

With coverage f, a look returns "seen" with probability b_k f; if not seen the
belief becomes b_k (1 - f) / (1 - b_k f). A planner that knows the true look
model can therefore tell where looking is decisive (large f) and where it is
not. Conditions run in the same ray-cast world:

  A  fixed prior  + hand look model   (her current system)
  B  world-model prior + hand look model
  C  world-model prior + world-model look model   (full world model)
  D  oracle prior + oracle look model  (upper bound)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import bridge as B
from .experiments import EVAL_SEED, SEED_RUNS, cluster_boot, fit_baselines, make_set, route_table
from .prior import WorldModelPrior
from .sim import SimConfig, raycast

m, m6, old = B.m, B.m6, B.old
HAND_BRANCHES = m.observation_branches


def _cell(rc):
    return (int(np.floor(rc[0])), int(np.floor(rc[1])))


def visible_cols(ep, view_rc, r):
    """Corridor-k columns a look from view_rc would see if the corridor were empty."""
    empty = np.zeros_like(ep["walls"])
    vis, _ = raycast(ep["walls"], empty, [_cell(view_rc)], ep["sensor_range"])
    return vis[r["row"]:r["row"] + r["width"], r["col0"]:r["col1"] + 1].any(axis=0)


def unseen_cols(ep, r):
    return ~ep["obs_free"][r["row"]:r["row"] + r["width"], r["col0"]:r["col1"] + 1].any(axis=0)


def coverage_wm(P, ep, r, vis):
    sl = P[r["row"]:r["row"] + r["width"], r["col0"]:r["col1"] + 1].max(axis=0)
    un = unseen_cols(ep, r)
    tot = sl[un].sum()
    return float(sl[un & vis].sum() / tot) if tot > 0 else 0.0


def coverage_oracle(ep, r, vis, block_len):
    un = unseen_cols(ep, r)
    n = len(un)
    fs = []
    for L in range(block_len[0], block_len[1] + 1):
        hits = [vis[s:s + L].any() for s in range(n - L + 1) if un[s:s + L].all()]
        if hits:
            fs.append(np.mean(hits))
    return float(np.mean(fs)) if fs else 0.0


def look_truth(ep, view_rc, r):
    """Executed look: does a ray cast with the true obstacles hit an obstacle in corridor k?"""
    _, occ = raycast(ep["walls"], ep["obstacles"], [_cell(view_rc)], ep["sensor_range"])
    return bool(occ[r["row"]:r["row"] + r["width"], r["col0"]:r["col1"] + 1].any())


def make_branches(cov):
    """Observation model for her solver: coverage-based looks."""
    def observation_branches(x, b, o):
        f = cov.get((x, o), 0.0)
        if f <= 0:
            return
        i = m.OBSTACLES.index(o)
        p = b[i]
        for z, w, post in ((1, p * f, 1.0), (0, 1 - p * f, p * (1 - f) / (1 - p * f) if p * f < 1 else 0.0)):
            if w > 0:
                upd = list(b); upd[i] = post
                yield w, tuple(upd), z
    return observation_branches


def install_look(tables, prior, mode, cov):
    B.install(tables, prior)
    if mode == "hand":
        m.observation_branches = HAND_BRANCHES
    else:
        m.observation_branches = make_branches(cov)
        # ACCURACY gates which looks exist and ranks them for 'always_look'
        m.ACCURACY = {k: (v if v > 0 else None) for k, v in cov.items()}
    m.solve.cache_clear()


def execute_raycast(policy, ep, tables, truth_look, budget, c, mode, cov):
    x, b, h = "A", m.PRIOR, budget
    total, senses, moves, useful = 0.0, 0, 0, 0
    seen_before = set()
    while True:
        kind, target = m.choose(policy, x, b, h, budget, c)
        if kind == "commit":
            length, affected = m.ROUTE_DATA[x, target]
            crash = any(ep["routes"][i]["blocked"] for i in affected)
            total += m.CRASH if crash else length
            return dict(cost=total, crash=int(crash), senses=senses, moves=moves, useful=useful)
        if kind == "move":
            total += m.MOVE_COST[x, target]; x = target; moves += 1
        else:
            i = m.OBSTACLES.index(target)
            z = int(truth_look[x, i])
            useful += int((x, i) not in seen_before)
            seen_before.add((x, i))
            upd = list(b)
            if mode == "hand":
                _, upd[i] = old.posterior(b[i], z, tables["ACCURACY"][x, target])
            else:
                f = cov[x, target]
                upd[i] = 1.0 if z else b[i] * (1 - f) / (1 - b[i] * f)
            b = tuple(upd); total += c; senses += 1
        h -= 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-maps", type=int, default=1000)
    ap.add_argument("--horizons", default="2,3")
    ap.add_argument("--cost", type=float, default=1.0)
    ap.add_argument("--ckpt", default=SEED_RUNS[0] + "/wm.pt")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = SimConfig()
    fixed_p, logit_w = fit_baselines(cfg)
    eps = make_set(args.n_maps, EVAL_SEED, cfg)
    wm = WorldModelPrior.load(args.ckpt)
    Ps = [wm.predict_cells(ep["walls"], ep["obs_free"], ep["obs_occ"]) for ep in eps]
    rows = route_table(eps, cfg, fixed_p, logit_w, {"wm": Ps})
    by_map = {}
    for r in rows:
        by_map.setdefault(r["map"], []).append(r)

    # Per map: tables, visibility, coverage models, executed look outcomes.
    prep = []
    cov_err = []
    for i, ep in enumerate(eps):
        tables = B.build_tables(ep)
        cw, co, truth_look = {}, {}, {}
        for x, rc in tables["POSITIONS"].items():
            for k, r in enumerate(ep["routes"]):
                o = tables["OBSTACLES"][k]
                vis = visible_cols(ep, rc, r) & unseen_cols(ep, r)
                cw[x, o] = coverage_wm(Ps[i], ep, r, vis) if vis.any() else 0.0
                co[x, o] = coverage_oracle(ep, r, vis, cfg.block_len) if vis.any() else 0.0
                truth_look[x, k] = look_truth(ep, rc, r) if vis.any() else False
                if vis.any() and r["blocked"] and by_map[i][k]["undecided"]:
                    cov_err.append((cw[x, o], co[x, o], truth_look[x, k]))
        prep.append((tables, cw, co, truth_look))
    print(f"prepared {len(eps)} maps ({time.time() - t0:.0f}s)")

    conds = {"A_fixed_hand": ("fixed", "hand", None), "B_wm_hand": ("wm", "hand", None),
             "C_wm_wm": ("wm", "wm", 1), "D_oracle_oracle": ("oracle", "oracle", 2)}
    R = dict(params=dict(n_maps=len(eps), sensing_cost=args.cost, crash=m.CRASH))
    cov_err = np.array(cov_err, float)
    if len(cov_err):
        R["coverage_check"] = dict(
            n=int(len(cov_err)),
            wm_vs_oracle_mae=float(np.abs(cov_err[:, 0] - cov_err[:, 1]).mean()),
            mean_wm=float(cov_err[:, 0].mean()), mean_oracle=float(cov_err[:, 1].mean()),
            empirical_hit_rate=float(cov_err[:, 2].mean()))
    for H in map(int, args.horizons.split(",")):
        res = {}
        for name, (prior_key, mode, ci) in conds.items():
            for pol in ("never_look", "always_look", "greedy_voi", "pomdp"):
                lst = []
                for i, ep in enumerate(eps):
                    tables, cw, co, tl = prep[i]
                    cov = None if ci is None else (cw if ci == 1 else co)
                    install_look(tables, [r[prior_key] for r in by_map[i]], mode, cov)
                    lst.append(dict(map=i, **execute_raycast(pol, ep, tables, tl, H, args.cost, mode, cov)))
                mp = [d["map"] for d in lst]
                res[f"{name}/{pol}"] = {f: cluster_boot([d[f] for d in lst], mp)
                                        for f in ("cost", "crash", "senses", "moves", "useful")}
                res[f"{name}/{pol}"]["_costs"] = [d["cost"] for d in lst]
            print(f"H={H} {name} done ({time.time() - t0:.0f}s): pomdp cost "
                  f"{res[f'{name}/pomdp']['cost']['mean']:.3f} crash {res[f'{name}/pomdp']['crash']['mean']:.3f} "
                  f"senses {res[f'{name}/pomdp']['senses']['mean']:.3f}")
        # paired differences vs her current system (A), same maps
        for name in conds:
            for pol in ("greedy_voi", "pomdp"):
                b = np.array(res[f"{name}/{pol}"]["_costs"])
                for ref in ("A_fixed_hand", "B_wm_hand"):
                    a = np.array(res[f"{ref}/{pol}"]["_costs"])
                    res[f"{name}/{pol}"][f"d_cost_vs_{ref[0]}"] = cluster_boot(b - a, list(range(len(a))))
            b = np.array(res[f"{name}/pomdp"]["_costs"]); a = np.array(res[f"{name}/never_look"]["_costs"])
            res[f"{name}/pomdp"]["d_cost_vs_never_look"] = cluster_boot(b - a, list(range(len(a))))
        for v in res.values():
            v.pop("_costs", None)
        R[f"H{H}"] = res
    m.observation_branches = HAND_BRANCHES
    R["runtime_s"] = time.time() - t0
    (out / "bridge_look.json").write_text(json.dumps(R, indent=2))
    print(f"wrote {out}/bridge_look.json ({R['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
