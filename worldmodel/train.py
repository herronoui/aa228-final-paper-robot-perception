"""Generate data, train the occupancy world model, calibrate it, and evaluate.

    python -m worldmodel.train --out runs/default                 # full run
    python -m worldmodel.train --out runs/smoke --n-train 400 --n-val 100 --n-test 100 --epochs 2

Writes to --out:
  wm.pt               checkpoint (weights, temperature, config)
  metrics.json        cell- and route-level metrics (Tables in Sec. VI-C)
  tables.tex          LaTeX rows ready to paste into the paper
  reliability.png     reliability diagram (fixed prior, raw model, calibrated)
  temperature_sweep.json  route-level metrics for the miscalibration experiment
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import OccupancyUNet, n_params
from .prior import route_prior
from .sim import (SimConfig, bayes_route_posterior, encode_input, route_slices,
                  routes_to_array, sample_episode)


# ----------------------------------------------------------------------- data
def make_split(n, seed, cfg):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 4, cfg.H, cfg.W), np.uint8)
    Y = np.zeros((n, cfg.H, cfg.W), np.uint8)
    R = np.zeros((n, 5, 6), np.float32)
    OF = np.zeros((n, cfg.H, cfg.W), bool)
    OO = np.zeros((n, cfg.H, cfg.W), bool)
    for i in range(n):
        ep = sample_episode(rng, cfg)
        X[i] = encode_input(ep["walls"], ep["obs_free"], ep["obs_occ"])
        Y[i] = ep["obstacles"]
        R[i] = routes_to_array(ep["routes"])
        OF[i], OO[i] = ep["obs_free"], ep["obs_occ"]
    return dict(X=X, Y=Y, R=R, obs_free=OF, obs_occ=OO)


DEVICE = "cpu"


def batches(split, bs, shuffle, rng=None):
    idx = np.arange(len(split["X"]))
    if shuffle:
        rng.shuffle(idx)
    for s in range(0, len(idx), bs):
        j = idx[s:s + bs]
        x = torch.from_numpy(split["X"][j]).float().to(DEVICE)
        y = torch.from_numpy(split["Y"][j]).float().to(DEVICE)
        m = x[:, 3] > 0                                 # loss only on unknown cells
        yield x, y, m


def masked_bce(logits, y, m):
    return F.binary_cross_entropy_with_logits(logits[m], y[m])


@torch.no_grad()
def collect_logits(model, split, bs=128):
    model.eval()
    L, Y = [], []
    for x, y, m in batches(split, bs, False):
        lg = model(x)
        L.append(lg[m].cpu()); Y.append(y[m].cpu())
    return torch.cat(L), torch.cat(Y)


@torch.no_grad()
def predict_maps(model, split, T, bs=128):
    model.eval()
    out = []
    for x, _, _ in batches(split, bs, False):
        out.append(torch.sigmoid(model(x) / T).cpu().numpy())
    P = np.concatenate(out)
    P[split["obs_free"]] = 0.0
    P[split["obs_occ"]] = 1.0
    P[split["X"][:, 0] > 0] = 0.0
    return P


def fit_temperature(logits, y):
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(logits / logT.exp(), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.detach().exp())


# -------------------------------------------------------------------- metrics
def binary_metrics(p, y, n_bins=15):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    y = np.asarray(y, np.float64)
    brier = float(np.mean((p - y) ** 2))
    nll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece, curve = 0.0, []
    for b in range(n_bins):
        sel = bins == b
        if sel.any():
            conf, acc = p[sel].mean(), y[sel].mean()
            ece += sel.mean() * abs(conf - acc)
            curve.append((float(conf), float(acc), int(sel.sum())))
    return dict(brier=brier, nll=nll, ece=float(ece), n=int(len(y))), curve


def route_eval(split, P, fixed_p, cfg, modes=("mass", "indep", "max")):
    """Route-level P(blocked) from each prior vs. ground truth."""
    preds = {k: [] for k in ("fixed", "oracle", *[f"learned_{m}" for m in modes])}
    truth, undecided = [], []
    for i in range(len(split["X"])):
        for r in split["R"][i]:
            if r[0] < 0:
                continue
            row, w, c0, c1, p_true, blocked = r
            of, oo = split["obs_free"][i], split["obs_occ"][i]
            seen_block = oo[int(row):int(row + w), int(c0):int(c1) + 1].any()
            preds["fixed"].append(bayes_route_posterior(fixed_p, row, w, c0, c1, of, oo, cfg.block_len))
            preds["oracle"].append(bayes_route_posterior(p_true, row, w, c0, c1, of, oo, cfg.block_len))
            sl = route_slices(row, w, c0, c1)
            for m in modes:
                preds[f"learned_{m}"].append(route_prior(P[i], sl, mode=m,
                                                         block_len=np.mean(cfg.block_len)))
            truth.append(blocked)
            undecided.append(not seen_block)
    truth, und = np.array(truth), np.array(undecided)
    res = {}
    for k, v in preds.items():
        v = np.array(v)
        res[k] = dict(all=binary_metrics(v, truth)[0], undecided=binary_metrics(v[und], truth[und])[0])
    res["n_routes"] = int(len(truth))
    res["n_undecided"] = int(und.sum())
    res["blocked_rate"] = float(truth.mean())
    return res


def plot_reliability(curves, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping reliability plot")
        return
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.plot([0, 1], [0, 1], ls="--", c="0.6", lw=1)
    for name, curve in curves.items():
        if curve:
            c, a, _ = zip(*curve)
            ax.plot(c, a, marker="o", ms=3, lw=1.2, label=name)
    ax.set_xlabel("Predicted P(obstacle)")
    ax.set_ylabel("Observed frequency")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    ap.add_argument("--zone", action="store_true", help="context (damage-zone) map distribution")
    ap.add_argument("--zone-e", type=float, default=4.0, help="context strength (logit shift at the zone centre)")
    args = ap.parse_args()

    global DEVICE
    if args.device == "auto":
        DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        DEVICE = args.device
    print(f"device: {DEVICE}")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    cfg = SimConfig(zone=args.zone, zone_e=args.zone_e)

    t0 = time.time()
    # Disjoint generator seeds -> held-out map layouts for val/test.
    train = make_split(args.n_train, 1000 * args.seed + 1, cfg)
    val = make_split(args.n_val, 1000 * args.seed + 2, cfg)
    test = make_split(args.n_test, 1000 * args.seed + 3, cfg)
    print(f"data: {args.n_train}/{args.n_val}/{args.n_test} maps in {time.time() - t0:.1f}s")

    # Fixed baselines estimated from training data only.
    m_tr = train["X"][:, 3] > 0
    fixed_cell_p = float(train["Y"][m_tr].mean())
    r_tr = train["R"][train["R"][..., 0] >= 0]
    fixed_route_p = float(r_tr[:, 5].mean())

    model_kwargs = dict(in_ch=4, base=args.base)
    model = OccupancyUNet(**model_kwargs).to(DEVICE)
    print(f"model: {n_params(model):,} parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    rng = np.random.default_rng(args.seed)

    best, best_state = float("inf"), None
    t_train = time.time()
    for ep in range(args.epochs):
        model.train()
        tot, nb = 0.0, 0
        for x, y, m in batches(train, args.bs, True, rng):
            loss = masked_bce(model(x), y, m)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        lv, yv = collect_logits(model, val)
        vloss = F.binary_cross_entropy_with_logits(lv, yv).item()
        print(f"epoch {ep + 1:2d}  train {tot / nb:.4f}  val {vloss:.4f}")
        if vloss < best:
            best, best_state = vloss, {k: v.clone() for k, v in model.state_dict().items()}
    train_time = time.time() - t_train
    model.load_state_dict(best_state)
    model = model.cpu(); DEVICE = "cpu"          # eval on CPU for determinism

    lv, yv = collect_logits(model, val)
    T = fit_temperature(lv, yv)
    print(f"temperature: {T:.3f}")

    # ---- cell-level metrics on held-out test maps
    lt, yt = collect_logits(model, test)
    yt_np = yt.numpy()
    cell = {}
    curves = {}
    cell["fixed"], curves["Fixed prior"] = binary_metrics(np.full_like(yt_np, fixed_cell_p), yt_np)
    cell["raw"], curves["World model (raw)"] = binary_metrics(torch.sigmoid(lt).numpy(), yt_np)
    cell["calibrated"], curves["World model (calibrated)"] = binary_metrics(torch.sigmoid(lt / T).numpy(), yt_np)
    plot_reliability(curves, out / "reliability.png")

    # ---- route-level metrics
    P = predict_maps(model, test, T)
    routes = route_eval(test, P, fixed_route_p, cfg)

    # ---- miscalibration sweep (route-level, mass mode)
    sweep = {}
    for tau in (0.25, 0.5, 1.0, 2.0, 4.0):
        Pt = predict_maps(model, test, T * tau)
        r = route_eval(test, Pt, fixed_route_p, cfg, modes=("mass",))
        sweep[str(tau)] = r["learned_mass"]

    metrics = dict(
        config=cfg.to_dict(), args=vars(args), n_params=n_params(model),
        train_time_s=train_time, temperature=T,
        fixed_cell_p=fixed_cell_p, fixed_route_p=fixed_route_p,
        cell=cell, route=routes,
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "temperature_sweep.json").write_text(json.dumps(sweep, indent=2))
    torch.save(dict(state_dict=model.state_dict(), model_kwargs=model_kwargs,
                    temperature=T, sim_config=cfg.to_dict()), out / "wm.pt")

    # ---- LaTeX rows
    f = lambda d: f"{d['brier']:.3f} & {d['nll']:.3f} & {d['ece']:.3f}"
    lines = [
        "% Table: world-model prediction quality (occluded cells, held-out maps)",
        f"Fixed prior                  & {f(cell['fixed'])} \\\\",
        f"World model (uncalibrated)   & {f(cell['raw'])} \\\\",
        f"World model (temp.\\ scaled)  & {f(cell['calibrated'])} \\\\",
        "",
        "% Table: route-level P(blocked), routes whose blockage is not yet visible",
        f"Fixed prior + Bayes          & {f(routes['fixed']['undecided'])} \\\\",
        f"World model (mass)           & {f(routes['learned_mass']['undecided'])} \\\\",
        f"World model (indep.)         & {f(routes['learned_indep']['undecided'])} \\\\",
        f"Oracle prior + Bayes         & {f(routes['oracle']['undecided'])} \\\\",
    ]
    (out / "tables.tex").write_text("\n".join(lines) + "\n")

    print("\ncell-level (test):")
    for k, v in cell.items():
        print(f"  {k:12s} brier {v['brier']:.4f}  nll {v['nll']:.4f}  ece {v['ece']:.4f}")
    print(f"route-level, undecided routes (n={routes['n_undecided']}):")
    for k in ("fixed", "learned_mass", "learned_indep", "learned_max", "oracle"):
        v = routes[k]["undecided"]
        print(f"  {k:14s} brier {v['brier']:.4f}  nll {v['nll']:.4f}  ece {v['ece']:.4f}")
    print(f"\nwrote {out}/")


if __name__ == "__main__":
    main()
