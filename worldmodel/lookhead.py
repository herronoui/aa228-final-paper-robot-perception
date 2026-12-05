"""Action-conditioned look head: learn f(x, k) = P(look from x reveals route k's
obstacle | route k blocked) directly, instead of the analytic coverage rule
(Eq. coverage in the paper, bridge_look.coverage_wm).

    python -m worldmodel.lookhead --out results

Input per (map, viewpoint x, route k), 7 channels on the 48x48 grid:
  the world model's 4 input channels, its predicted cell probabilities P (frozen),
  the mask of route-k cells a look from x can see (V(x,k), unseen only),
  and the mask of route-k cells not yet seen (U_k).
A small CNN produces per-cell features; we pool them over V and over U, append
the analytic coverage f_wm and the visible fraction |V|/|U|, and an MLP outputs
the logit of f. Trained with BCE on executed ray-cast looks at blocked,
undecided routes in training maps from generator seeds disjoint from evaluation.

Evaluation (same 2,000 held-out maps as bridge_look.py):
  1. prediction: Brier / NLL / ECE of reveal on blocked undecided looks, for the
     analytic rule, the learned head, and the generator-exact (oracle) coverage;
  2. decisions: the unmodified POMDP planner with the world-model prior and
     (C) the analytic look model vs. (E) the learned head, paired.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import bridge as B
from . import bridge_look as BL
from .experiments import (EVAL_SEED, SEED_RUNS, _clip, cluster_boot, ece, fit_baselines,
                          make_set, route_table)
from .prior import WorldModelPrior
from .sim import SimConfig, encode_input

TRAIN_SEED, VAL_SEED = 550_001, 560_001     # disjoint from train.py (1000 s + {1,2,3}) and EVAL_SEED
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------- samples
def map_samples(ep, P, tables, cfg, all_routes=False):
    """Per viewpoint x and route k with a non-empty visible unseen stretch:
    masks, analytic and oracle coverage, executed outcome."""
    out = []
    for x, rc in tables["POSITIONS"].items():
        for k, r in enumerate(ep["routes"]):
            un = BL.unseen_cols(ep, r)
            vis = BL.visible_cols(ep, rc, r) & un
            if not vis.any():
                continue
            undecided = not ep["obs_occ"][r["row"]:r["row"] + r["width"], r["col0"]:r["col1"] + 1].any()
            if not all_routes and not (r["blocked"] and undecided):
                continue
            V = np.zeros(ep["walls"].shape, bool); U = np.zeros_like(V)
            rows = slice(r["row"], r["row"] + r["width"]); c0 = r["col0"]
            U[rows, c0:r["col1"] + 1] = un[None, :]
            V[rows, c0:r["col1"] + 1] = vis[None, :]
            U &= ~ep["walls"]; V &= ~ep["walls"]
            out.append(dict(x=x, k=k, V=V, U=U, f_wm=BL.coverage_wm(P, ep, r, vis),
                            f_or=BL.coverage_oracle(ep, r, vis, cfg.block_len),
                            vis_frac=float(vis.sum() / un.sum()),
                            y=float(BL.look_truth(ep, rc, r)),
                            blocked=bool(r["blocked"]), undecided=undecided))
    return out


def build_dataset(n, seed, cfg, wm):
    eps = make_set(n, seed, cfg)
    maps, S = [], []
    for i, ep in enumerate(eps):
        P = wm.predict_cells(ep["walls"], ep["obs_free"], ep["obs_occ"])
        tables = B.build_tables(ep)
        base = np.concatenate([encode_input(ep["walls"], ep["obs_free"], ep["obs_occ"]).astype(np.float32),
                               P[None].astype(np.float32)])
        maps.append(base)
        for s in map_samples(ep, P, tables, cfg):
            s["map"] = i; S.append(s)
    return np.stack(maps), S


_CACHE = {}


def _dev(maps, S):
    """Device-resident copies of the shared map stack and per-look masks/scalars."""
    key = id(S)
    if key not in _CACHE:
        _CACHE[key] = dict(
            m=torch.from_numpy(maps).to(DEVICE),
            mi=torch.tensor([s["map"] for s in S], device=DEVICE),
            V=torch.from_numpy(np.stack([s["V"] for s in S])).to(DEVICE),
            U=torch.from_numpy(np.stack([s["U"] for s in S])).to(DEVICE),
            sc=torch.tensor([[s["f_wm"], s["vis_frac"]] for s in S], dtype=torch.float32, device=DEVICE),
            y=torch.tensor([s["y"] for s in S], dtype=torch.float32, device=DEVICE))
    return _CACHE[key]


def to_tensors(maps, S, idx):
    c = _dev(maps, S)
    idx = torch.as_tensor(np.asarray(list(idx)), device=DEVICE)
    V = c["V"][idx].float()[:, None]; U = c["U"][idx].float()[:, None]
    return torch.cat([c["m"][c["mi"][idx]], V, U], 1), V, U, c["sc"][idx], c["y"][idx]


# ---------------------------------------------------------------- model
class LookHead(nn.Module):
    def __init__(self, cin=7, ch=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin, ch, 3, padding=1), nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=4, dilation=4), nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU())
        self.mlp = nn.Sequential(nn.Linear(2 * ch + 2, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x, V, U, sc):
        h = self.conv(x)
        pv = (h * V).sum((2, 3)) / V.sum((2, 3)).clamp(min=1)
        pu = (h * U).sum((2, 3)) / U.sum((2, 3)).clamp(min=1)
        logit_f = torch.logit(sc[:, :1].clamp(1e-3, 1 - 1e-3))     # residual on the analytic rule
        return logit_f[:, 0] + self.mlp(torch.cat([pv, pu, sc], 1))[:, 0]


def predict(model, maps, S, bs=512):
    model.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(S), bs):
            x, V, U, sc, _ = to_tensors(maps, S, range(s, min(s + bs, len(S))))
            out.append(torch.sigmoid(model(x, V, U, sc)).cpu())
    return torch.cat(out).numpy()


def train_head(tr, va, epochs=30, bs=256, lr=2e-3, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = LookHead().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, hist = 1e9, None, []
    yv = np.array([s["y"] for s in va[1]])
    for ep in range(epochs):
        model.train(); idx = rng.permutation(len(tr[1]))
        for s in range(0, len(idx), bs):
            x, V, U, sc, y = to_tensors(tr[0], tr[1], idx[s:s + bs])
            loss = F.binary_cross_entropy_with_logits(
                model(x, V, U, sc), y)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        p = _clip(predict(model, *va))
        nll = float(-(yv * np.log(p) + (1 - yv) * np.log(1 - p)).mean())
        hist.append(nll)
        if nll < best:
            best, best_state = nll, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, hist


def reveal_metrics(p, y, maps):
    p, y = _clip(p), np.asarray(y, float)
    b, n = (p - y) ** 2, -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return dict(brier=cluster_boot(b, maps), nll=cluster_boot(n, maps), ece=ece(p, y),
                mean_pred=float(p.mean()), mean_obs=float(y.mean())), b, n


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--n-maps", type=int, default=2000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--horizons", default="2,3")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--ckpt", default=SEED_RUNS[0] + "/wm.pt")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = SimConfig()
    wm = WorldModelPrior.load(args.ckpt)
    tr = build_dataset(args.n_train, TRAIN_SEED, cfg, wm)
    va = build_dataset(args.n_val, VAL_SEED, cfg, wm)
    print(f"train {len(tr[1])} looks, val {len(va[1])} looks ({time.time() - t0:.0f}s)")

    # Evaluation maps: identical to bridge_look.py
    fixed_p, logit_w = fit_baselines(cfg)
    eps = make_set(args.n_maps, EVAL_SEED, cfg)
    Ps = [wm.predict_cells(ep["walls"], ep["obs_free"], ep["obs_occ"]) for ep in eps]
    rows = route_table(eps, cfg, fixed_p, logit_w, {"wm": Ps})
    by_map = {}
    for r in rows:
        by_map.setdefault(r["map"], []).append(r)
    ev_maps, ev_all, prep = [], [], []
    for i, ep in enumerate(eps):
        tables = B.build_tables(ep)
        base = np.concatenate([encode_input(ep["walls"], ep["obs_free"], ep["obs_occ"]).astype(np.float32),
                               Ps[i][None].astype(np.float32)])
        ev_maps.append(base)
        S = map_samples(ep, Ps[i], tables, cfg, all_routes=True)
        for s in S:
            s["map"] = i
        ev_all.extend(S)
        prep.append(tables)
    ev_maps = np.stack(ev_maps)
    print(f"eval {len(ev_all)} candidate looks ({time.time() - t0:.0f}s)")

    R = dict(params=dict(n_train_maps=args.n_train, n_val_maps=args.n_val, n_train_looks=len(tr[1]),
                         n_val_looks=len(va[1]), n_eval_maps=len(eps), device=DEVICE,
                         n_params=sum(p.numel() for p in LookHead().parameters())))
    seeds = [int(s) for s in args.seeds.split(",")]
    tgt = [j for j, s in enumerate(ev_all) if s["blocked"] and s["undecided"]]
    y = np.array([ev_all[j]["y"] for j in tgt]); mp = [ev_all[j]["map"] for j in tgt]
    pred = {"analytic": np.array([ev_all[j]["f_wm"] for j in tgt]),
            "oracle": np.array([ev_all[j]["f_or"] for j in tgt])}
    heads = {}
    for sd in seeds:
        model, hist = train_head(tr, va, epochs=args.epochs, seed=sd)
        p_all = predict(model, ev_maps, ev_all)
        heads[sd] = p_all
        pred[f"head_s{sd}"] = p_all[tgt]
        R[f"val_nll_curve_s{sd}"] = hist
        print(f"seed {sd} trained ({time.time() - t0:.0f}s)")
    pm = {}
    _, b_ref, n_ref = reveal_metrics(pred["analytic"], y, mp)
    for k, p in pred.items():
        met, b, n = reveal_metrics(p, y, mp)
        met["d_brier_vs_analytic"] = cluster_boot(b - b_ref, mp)
        met["d_nll_vs_analytic"] = cluster_boot(n - n_ref, mp)
        pm[k] = met
    R["prediction"] = dict(n_looks=len(tgt), n_maps=len(set(mp)), **pm)
    for k in pred:
        print(f"  {k:10s} brier {pm[k]['brier']['mean']:.4f} nll {pm[k]['nll']['mean']:.4f} "
              f"ece {pm[k]['ece']:.4f} pred {pm[k]['mean_pred']:.3f} obs {pm[k]['mean_obs']:.3f}")

    # Decisions: world-model prior with analytic (C) vs learned (E) look model, ray-cast world.
    m = BL.m
    cov_keys = {"C_wm_wm": None, **{f"E_wm_head_s{sd}": sd for sd in seeds}}
    per_map = {}
    for j, s in enumerate(ev_all):
        per_map.setdefault(s["map"], []).append(j)
    for H in map(int, args.horizons.split(",")):
        res = {}
        for name, sd in cov_keys.items():
            for pol in ("never_look", "pomdp"):
                lst = []
                for i, ep in enumerate(eps):
                    tables = prep[i]
                    cov = {(x, o): 0.0 for x in tables["POSITIONS"] for o in tables["OBSTACLES"]}
                    tl = {(x, k): False for x in tables["POSITIONS"] for k in range(len(ep["routes"]))}
                    for j in per_map.get(i, []):
                        s = ev_all[j]; o = tables["OBSTACLES"][s["k"]]
                        cov[s["x"], o] = s["f_wm"] if sd is None else float(heads[sd][j])
                        tl[s["x"], s["k"]] = bool(s["y"])
                    BL.install_look(tables, [r["wm"] for r in by_map[i]], "wm", cov)
                    lst.append(dict(map=i, **BL.execute_raycast(pol, ep, tables, tl, H, 1.0, "wm", cov)))
                res[f"{name}/{pol}"] = {f: cluster_boot([d[f] for d in lst], [d["map"] for d in lst])
                                        for f in ("cost", "crash", "senses", "moves")}
                res[f"{name}/{pol}"]["_c"] = np.array([d["cost"] for d in lst])
            print(f"H={H} {name}: cost {res[f'{name}/pomdp']['cost']['mean']:.3f} "
                  f"crash {res[f'{name}/pomdp']['crash']['mean']:.3f} ({time.time() - t0:.0f}s)")
        idx = list(range(len(eps)))
        for name in cov_keys:
            res[f"{name}/pomdp"]["d_cost_vs_C"] = cluster_boot(res[f"{name}/pomdp"]["_c"] - res["C_wm_wm/pomdp"]["_c"], idx)
            res[f"{name}/pomdp"]["d_cost_vs_never_look"] = cluster_boot(
                res[f"{name}/pomdp"]["_c"] - res[f"{name}/never_look"]["_c"], idx)
        ens = np.mean([res[f"E_wm_head_s{sd}/pomdp"]["_c"] for sd in seeds], 0)
        res["E_mean_over_seeds_d_cost_vs_C"] = cluster_boot(ens - res["C_wm_wm/pomdp"]["_c"], idx)
        for v in res.values():
            if isinstance(v, dict):
                v.pop("_c", None)
        R[f"H{H}"] = res
    m.observation_branches = BL.HAND_BRANCHES
    R["runtime_s"] = time.time() - t0
    (out / "lookhead.json").write_text(json.dumps(R, indent=2))
    print(f"wrote {out}/lookhead.json ({R['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
