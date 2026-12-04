"""Run Aytan's POMDP planner (planner_aytan/iteration5.py, iteration6.py, unmodified)
on procedurally generated maps, with the route prior supplied by
(a) a fixed prior, (b) the learned occupancy world model, or (c) the oracle.

    python -m worldmodel.bridge --out results

Her planner reads module-level tables (positions, obstacles, prior, routes,
sensor accuracy, viewpoint moves). For each generated map we fill those
tables, clear her caches, and call her code:

  - one hidden obstacle per corridor ("O{k}"): is route k blocked?
  - viewpoints: "A" (centre of the start area) and "M{k}" (mouth of corridor k);
    A connects to every mouth, each mouth back to A (star graph, as in her map)
  - sensor accuracy: her model, q = 0.5 + 0.45 exp(-d/3) within 6 m and with line
    of sight past known walls, aimed at the corridor midpoint
  - committing from viewpoint x to route k costs the path length, or her crash
    cost (40) if route k is blocked
  - as in her map, a guaranteed-free 'safe_detour' exists, 14/6 times the
    shortest corridor route from A
  - 1 grid cell = 0.125 m (her map is 6 m start to goal)

The planner never sees ground truth. The executor below mirrors her
`iteration5.execute` (replan after every action, common random numbers across
policies and priors) but decides collisions from the route's blockage state
instead of her single-map geometry.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np

from .experiments import (EVAL_SEED, SEED_RUNS, cluster_boot, fit_baselines, make_set,
                          predict_all, route_table)
from .sim import SimConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "planner_aytan"))
import iteration4 as old       # noqa: E402  (Aytan's code)
import iteration5 as m         # noqa: E402
import iteration6 as m6        # noqa: E402

CELL_M = 6.0 / 48      # our 48-cell maps span 6 m, like her start-to-goal distance
DETOUR_RATIO = 14.0 / 6.0   # her safe_detour vs shortcut length from A
POLICIES = m.POLICIES          # never_look, always_look, information_gain, greedy_voi, pomdp


# ------------------------------------------------------------ map -> her tables
def _to_m(rc):
    return (rc[1] * CELL_M, rc[0] * CELL_M)       # (x, y) in metres from (row, col)


def _los(walls, a, b, step=0.2):
    (r0, c0), (r1, c1) = a, b
    n = max(2, int(math.hypot(r1 - r0, c1 - c0) / step))
    for t in np.linspace(0, 1, n):
        r, c = r0 + t * (r1 - r0), c0 + t * (c1 - c0)
        if walls[int(math.floor(r)), int(math.floor(c))]:
            return False
    return True


def her_accuracy(walls, view_rc, target_rc):
    """Aytan's sensor model (iteration4.sensor_accuracy) on our map's known walls."""
    d = old.distance(_to_m(view_rc), _to_m(target_rc))
    if d > old.SENSOR_RANGE or not _los(walls, view_rc, target_rc):
        return None
    return 0.5 + 0.45 * math.exp(-d / 3.0)


def build_tables(ep, min_depth=2):
    """Viewpoints: A (start), M{k} (mouth of corridor k) and, when the robot has
    already seen at least `min_depth` cells into corridor k to be free, V{k}
    (the deepest such cell). V{k} is safe for the same reason her B is: the
    cells leading to it are known to be free. Looks at route k aim at the
    midpoint of its still-unseen stretch, where a blockage could be.
    """
    walls, routes, of = ep["walls"], ep["routes"], ep["obs_free"]
    H, W = walls.shape
    sw, gw = ep["start_w"], ep["goal_w"]
    goal = (H / 2, W - 1 - gw / 2)
    obstacles = tuple(f"O{k}" for k in range(len(routes)))
    pos = {"A": (H / 2, (sw + 1) / 2 + 0.5)}
    info = {}
    for k, r in enumerate(routes):
        row = r["row"] + (r["width"] - 1) / 2 + 0.5
        cols = np.arange(r["col0"], r["col1"] + 1)
        seen = of[r["row"]:r["row"] + r["width"], r["col0"]:r["col1"] + 1].any(axis=0)
        run = int(np.argmin(seen)) if not seen.all() else len(seen)   # contiguous seen-free from mouth
        unseen = cols[~seen]
        target = (row, float(unseen.mean()) + 0.5) if len(unseen) else None
        pos[f"M{k}"] = (row, sw + 0.5)
        vk = None
        if run >= min_depth:
            vk = f"V{k}"
            pos[vk] = (row, cols[run - 1] + 0.5)
        info[k] = dict(row=row, target=target, vk=vk, exit=(row, r["col1"] + 1.5))

    accuracy = {}
    for x, rc in pos.items():
        for k in info:
            t = info[k]["target"]
            accuracy[x, obstacles[k]] = None if t is None else her_accuracy(walls, rc, t)

    def to_mouth(x, j):
        """Distance from viewpoint x to the mouth of corridor j (via its own mouth if inside one)."""
        if x.startswith("V"):
            k = int(x[1:])
            back = old.distance(_to_m(pos[x]), _to_m(pos[f"M{k}"]))
            return back + old.distance(_to_m(pos[f"M{k}"]), _to_m(pos[f"M{j}"]))
        return old.distance(_to_m(pos[x]), _to_m(pos[f"M{j}"]))

    route_data, paths = {}, {}
    for x in pos:
        paths[x] = {}
        for k, r in enumerate(routes):
            if x == info[k]["vk"]:      # already inside corridor k: continue forward
                inside = (r["col1"] + 1.5 - pos[x][1]) * CELL_M
            else:
                inside = to_mouth(x, k) + (r["col1"] - r["col0"] + 2) * CELL_M
            length = inside + old.distance(_to_m(info[k]["exit"]), _to_m(goal))
            route_data[x, f"R{k}"] = (length, (k,))
            paths[x][f"R{k}"] = None          # her commit() only iterates the keys
    shortest_A = min(route_data["A", f"R{k}"][0] for k in range(len(routes)))
    for x in pos:
        back = old.distance(_to_m(pos[x]), _to_m(pos["A"])) if not x.startswith("V") else (
            old.distance(_to_m(pos[x]), _to_m(pos["M" + x[1:]])) + old.distance(_to_m(pos["M" + x[1:]]), _to_m(pos["A"])))
        route_data[x, "safe_detour"] = (back + DETOUR_RATIO * shortest_A, ())
        paths[x]["safe_detour"] = None
    mouths = tuple(f"M{k}" for k in range(len(routes)))
    neighbors = {"A": mouths}
    for k in info:
        mk, vk = f"M{k}", info[k]["vk"]
        neighbors[mk] = ("A",) + ((vk,) if vk else ())
        if vk:
            neighbors[vk] = (mk,)
    move_cost = {(x, y): old.distance(_to_m(pos[x]), _to_m(pos[y]))
                 for x, ys in neighbors.items() for y in ys}
    return dict(POSITIONS=pos, OBSTACLES=obstacles, PATHS=paths, ROUTE_DATA=route_data,
                ACCURACY=accuracy, NEIGHBORS=neighbors, MOVE_COST=move_cost)


def install(tables, prior):
    """Point Aytan's modules at this map's tables and clear her caches."""
    for k, v in tables.items():
        setattr(m, k, v)
    m.PRIOR = tuple(float(np.clip(p, 0.0, 1.0)) for p in prior)
    m6.WORLDS = tuple(itertools.product((0, 1), repeat=len(m.OBSTACLES)))
    m.solve.cache_clear()
    m6.oracle_world.cache_clear()


# ------------------------------------------------------------ execution
def make_noise(rng, tables, budget):
    return {(x, o, k): rng.random() for x in tables["POSITIONS"]
            for o in tables["OBSTACLES"] for k in range(budget)}


def execute(policy, truth, noise, budget, c):
    """Mirror of iteration5.execute with route-level collisions."""
    x, b, h = "A", m.PRIOR, budget
    total = 0.0
    senses = moves = 0
    counts = {}
    t0 = time.perf_counter()
    while True:
        kind, target = m.choose(policy, x, b, h, budget, c)
        if kind == "commit":
            length, affected = m.ROUTE_DATA[x, target]
            crash = any(truth[i] for i in affected)
            total += m.CRASH if crash else length
            return dict(cost=total, crash=int(crash), senses=senses, moves=moves,
                        move_then_sense=int(moves > 0 and senses > 0),
                        plan_ms=(time.perf_counter() - t0) * 1e3)
        if kind == "move":
            total += m.MOVE_COST[x, target]
            x = target
            moves += 1
        else:
            key = (x, target)
            k = counts.get(key, 0)
            counts[key] = k + 1
            q = m.ACCURACY[x, target]
            i = m.OBSTACLES.index(target)
            z = truth[i] if noise[x, target, k] < q else 1 - truth[i]
            upd = list(b)
            _, upd[i] = old.posterior(b[i], z, q)
            b = tuple(upd)
            total += c
            senses += 1
        h -= 1


def oracle_floor(tables, truth):
    """Cost if the truth were known for free: shortest open route from A (or crash)."""
    best = m.CRASH
    for (x, r), (length, affected) in tables["ROUTE_DATA"].items():
        if x == "A" and not any(truth[i] for i in affected):
            best = min(best, length)
    return best


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-maps", type=int, default=500)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--horizons", default="2,3")
    ap.add_argument("--cost", type=float, default=1.0, help="sensing cost (her default 1)")
    ap.add_argument("--ckpt", default=SEED_RUNS[0] + "/wm.pt")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    cfg = SimConfig()
    fixed_p, logit_w = fit_baselines(cfg)
    eps = make_set(args.n_maps, EVAL_SEED, cfg)          # same maps as experiments.py
    rows = route_table(eps, cfg, fixed_p, logit_w, {"wm": predict_all(args.ckpt, eps)})
    by_map = {}
    for r in rows:
        by_map.setdefault(r["map"], []).append(r)
    priors = ("fixed", "wm", "oracle")
    print(f"{len(eps)} maps ready ({time.time() - t_start:.0f}s)")

    R = dict(params=dict(n_maps=len(eps), reps=args.reps, sensing_cost=args.cost,
                         crash=m.CRASH, cell_m=CELL_M, ckpt=args.ckpt))
    for H in map(int, args.horizons.split(",")):
        recs = {(p, pol): [] for p in priors for pol in POLICIES}
        floors = []
        for i, ep in enumerate(eps):
            tables = build_tables(ep)
            truth = tuple(int(r["blocked"]) for r in by_map[i])
            noises = [make_noise(np.random.default_rng([i, rep, H]), tables, H)
                      for rep in range(args.reps)]
            floors.append(oracle_floor(tables, truth))
            for p in priors:
                install(tables, [r[p] for r in by_map[i]])
                for pol in POLICIES:
                    for noise in noises:
                        recs[p, pol].append(dict(map=i, **execute(pol, truth, noise, H, args.cost)))
        res = {"oracle_floor_cost": float(np.mean(floors))}
        for (p, pol), lst in recs.items():
            mp = [d["map"] for d in lst]
            res[f"{p}/{pol}"] = {f: cluster_boot([d[f] for d in lst], mp)
                                 for f in ("cost", "crash", "senses", "moves", "move_then_sense", "plan_ms")}
            if p != "fixed":
                ref = recs["fixed", pol]
                res[f"{p}/{pol}"]["d_cost_vs_fixed"] = cluster_boot(
                    [a["cost"] - b["cost"] for a, b in zip(lst, ref)], mp)
        R[f"H{H}"] = res
        print(f"H={H} done ({time.time() - t_start:.0f}s)")
        for p in priors:
            d = res[f"{p}/pomdp"]
            print(f"  {p:7s} pomdp cost {d['cost']['mean']:.3f} crash {d['crash']['mean']:.3f} "
                  f"senses {d['senses']['mean']:.3f} moves {d['moves']['mean']:.3f}")

    # Pruning benchmark (her iteration6 Planner) across maps, world-model prior.
    prune = {}
    for H in (2, 3, 4):
        ex_n, pr_n, ex_ms, pr_ms, same = [], [], [], [], 0
        for i, ep in enumerate(eps[:200]):
            tables = build_tables(ep)
            install(tables, [r["wm"] for r in by_map[i]])
            vals = []
            for flag, nodes, ms in ((False, ex_n, ex_ms), (True, pr_n, pr_ms)):
                m6.oracle_world.cache_clear()
                pl = m6.Planner(flag)
                t = time.perf_counter()
                v, _ = pl.solve("A", m.PRIOR, H, args.cost)
                ms.append((time.perf_counter() - t) * 1e3)
                nodes.append(pl.nodes)
                vals.append(v)
            same += math.isclose(vals[0], vals[1], abs_tol=1e-9)
        prune[H] = dict(maps=len(ex_n), identical_value=same,
                        exact_nodes=float(np.mean(ex_n)), pruned_nodes=float(np.mean(pr_n)),
                        node_reduction=float(1 - np.sum(pr_n) / np.sum(ex_n)),
                        exact_ms_median=float(median(ex_ms)), pruned_ms_median=float(median(pr_ms)),
                        speedup_median=float(median(np.array(ex_ms) / np.array(pr_ms))))
        print(f"prune H={H}: nodes {prune[H]['exact_nodes']:.1f} -> {prune[H]['pruned_nodes']:.1f}, "
              f"same value on {same}/{len(ex_n)} maps")
    R["pruning"] = prune
    R["runtime_s"] = time.time() - t_start
    (out / "bridge.json").write_text(json.dumps(R, indent=2))
    print(f"wrote {out}/bridge.json ({R['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
