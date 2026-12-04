"""Interface the POMDP planner calls: cell probabilities and route blockage priors.

Example (Aytan's planner):

    from worldmodel.prior import WorldModelPrior, route_prior
    wm = WorldModelPrior.load("runs/default/wm.pt")
    probs = wm.predict_cells(walls, obs_free, obs_occ)      # HxW array, P(obstacle)
    p_k = route_prior(probs, slices_k, mode="mass")          # P(route k blocked)

`slices_k` is a list of cross-sections along route k, each a (rows, cols) pair of
index arrays (see sim.route_slices for straight corridors). A blocking obstacle
is assumed to cover the full width of the route, so each slice's probability is
the max over its cells.

For the miscalibration experiment, pass `extra_temperature=tau` to load():
tau < 1 sharpens (overconfident), tau > 1 flattens (underconfident).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .model import OccupancyUNet
from .sim import encode_input


class WorldModelPrior:
    def __init__(self, model, temperature=1.0, extra_temperature=1.0, device="cpu"):
        self.model = model.to(device).eval()
        self.T = float(temperature) * float(extra_temperature)
        self.device = device

    @classmethod
    def load(cls, path, extra_temperature=1.0, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        model = OccupancyUNet(**ck["model_kwargs"])
        model.load_state_dict(ck["state_dict"])
        return cls(model, ck.get("temperature", 1.0), extra_temperature, device)

    @torch.no_grad()
    def predict_cells(self, walls, obs_free, obs_occ):
        """P(obstacle) per cell. Observed cells are copied through; walls get 0."""
        x = torch.from_numpy(encode_input(walls, obs_free, obs_occ)).float()[None].to(self.device)
        H, W = walls.shape
        ph, pw = (-H) % 8, (-W) % 8
        x = F.pad(x, (0, pw, 0, ph))
        logits = self.model(x)[0, :H, :W] / self.T
        p = torch.sigmoid(logits).cpu().numpy()
        p[obs_free] = 0.0
        p[obs_occ] = 1.0
        p[walls] = 0.0
        return p


def route_prior(cell_probs, slices, mode="mass", block_len=3.0):
    """P(route blocked) from per-cell obstacle probabilities.

    mode="indep": 1 - prod(1 - p_slice). Assumes slices independent; overestimates
                  for long routes because one obstacle spans several slices.
    mode="max":   max p_slice. Underestimates when the obstacle position is uncertain.
    mode="mass":  sum(p_slice) / block_len, clipped to [0, 1]. Uses
                  E[#blocked slices] = P(blocked) * E[obstacle length]; exact in
                  expectation for a calibrated model and known mean obstacle length.
    """
    ps = np.array([cell_probs[r, c].max() for r, c in slices])
    if mode == "indep":
        return float(1.0 - np.prod(1.0 - ps))
    if mode == "max":
        return float(ps.max())
    if mode == "mass":
        return float(np.clip(ps.sum() / block_len, 0.0, 1.0))
    raise ValueError(f"unknown mode {mode!r}")
