"""Example held-out map for the paper (Fig. 2): robot view, world-model prediction, truth.

    python -m worldmodel.fig_example --out results/figs --map 33
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from .experiments import EVAL_SEED, SEED_RUNS, fit_baselines, make_set, route_table
from .prior import WorldModelPrior
from .sim import SimConfig

WALL, UNKNOWN, FREE, OBS = 0, 1, 2, 3
BASE = ListedColormap(["#3a3a3a", "#cfcfcf", "#ffffff", "#000000"])


def base_image(ep):
    img = np.full(ep["walls"].shape, UNKNOWN)
    img[ep["obs_free"]] = FREE
    img[ep["obs_occ"]] = OBS
    img[ep["walls"]] = WALL
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figs")
    ap.add_argument("--map", type=int, default=33)
    args = ap.parse_args()
    cfg = SimConfig()
    fixed_p, logit_w = fit_baselines(cfg)
    eps = make_set(args.map + 1, EVAL_SEED, cfg)       # same maps as experiments.py
    ep = eps[args.map]
    P = WorldModelPrior.load(SEED_RUNS[0] + "/wm.pt").predict_cells(ep["walls"], ep["obs_free"], ep["obs_occ"])
    rows = route_table([ep], cfg, fixed_p, logit_w, {"wm": [P]})

    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    c1 = max(r["col1"] for r in ep["routes"]) + 2          # crop the goal area
    fig, axs = plt.subplots(1, 3, figsize=(3.45, 1.25))
    fig.subplots_adjust(left=0.0, right=0.84, top=0.86, bottom=0.02, wspace=0.42)
    img = base_image(ep)[:, :c1]
    unknown = img == UNKNOWN
    P = P[:, :c1]
    obstacles = ep["obstacles"][:, :c1]
    titles = ["(a) Robot's view", "(b) World model", "(c) Hidden truth"]
    for k, ax in enumerate(axs):
        ax.imshow(img, cmap=BASE, vmin=0, vmax=3, interpolation="nearest")
        ax.set_title(titles[k], fontsize=7, pad=2)
        ax.set_xticks([]); ax.set_yticks([])
    vp = np.array(ep["viewpoints"])
    axs[0].scatter(vp[:, 1], vp[:, 0], marker="^", s=9, c="#1f5fbf", linewidths=0)
    heat = np.ma.masked_where(~unknown, P)
    im = axs[1].imshow(heat, cmap="magma_r", vmin=0, vmax=0.3, interpolation="nearest")
    truth = np.ma.masked_where(~(obstacles & unknown), np.ones_like(P))
    axs[2].imshow(truth, cmap=ListedColormap(["#d62728"]), interpolation="nearest")
    for r, rec in zip(ep["routes"], rows):
        y = r["row"] + (r["width"] - 1) / 2
        x = c1 + 0.5
        axs[1].text(x, y, f"{rec['wm']:.2f}", color="#1f5fbf", fontsize=5.5, va="center", ha="left",
                    fontweight="bold", clip_on=False)
        axs[2].text(x, y, "blocked" if r["blocked"] else "free", color="#1f5fbf", fontsize=5,
                    va="center", ha="left", fontweight="bold", clip_on=False)
    cax = fig.add_axes([0.975, 0.2, 0.015, 0.55])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.15, 0.3])
    cb.ax.set_yticklabels(["0", ".15", "$\\geq$.3"])
    cb.ax.tick_params(labelsize=5, length=1.5)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "example_map.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / "example_map.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print({"wm": [round(r["wm"], 2) for r in rows], "fixed": [round(r["fixed"], 2) for r in rows],
           "logistic": [round(r["logistic"], 2) for r in rows], "blocked": [int(r["blocked"]) for r in rows],
           "debris": [bool(r["debris"]) for r in ep["routes"]], "width": [r["width"] for r in ep["routes"]],
           "viewpoints": len(vp), "range": round(ep["sensor_range"], 1)})


if __name__ == "__main__":
    main()
