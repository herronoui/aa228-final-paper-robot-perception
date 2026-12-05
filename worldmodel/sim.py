"""Procedural multi-route maps with uncertain obstacles and ray-cast observations.

Layout (matching the paper's setting: known walls, uncertain obstacles):
  - a start area on the left, a goal area on the right,
  - K straight horizontal corridors ("routes") between them, of width 1-3 cells,
  - each route is blocked by an obstacle with a probability that depends on
    visible structure: narrow corridors and corridors with visible debris near
    their mouth are more likely to be blocked.

The walls are known to the robot. Obstacles (blocks, debris, clutter) are
hidden until a ray from one of the robot's viewpoints reaches them. The world
model has to infer the hidden obstacles from (a) visible structure and
(b) which parts of each corridor have already been seen to be free.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

# Route record layout, used for padded arrays: (row, width, col0, col1, p_block, blocked)
ROUTE_FIELDS = ("row", "width", "col0", "col1", "p_block", "blocked")
MAX_ROUTES = 5


@dataclass
class SimConfig:
    H: int = 48
    W: int = 48
    start_w: tuple = (6, 10)        # start-area width range (cells)
    goal_w: tuple = (5, 8)          # goal-area width range (cells)
    n_routes: tuple = (2, MAX_ROUTES)
    widths: tuple = (1, 2, 3)       # corridor widths
    block_len: tuple = (2, 4)       # blocking obstacle length along the route, inclusive
    debris_prob: float = 0.3
    # logit P(blocked) = blk_a + blk_b * width + blk_c * debris
    blk_a: float = 1.0
    blk_b: float = -0.9
    blk_c: float = 2.0
    n_viewpoints: tuple = (1, 4)    # viewpoints per episode, inclusive
    sensor_range: tuple = (8.0, 20.0)
    n_rays: int = 360
    ray_step: float = 0.3
    clutter: tuple = (0, 6)         # random single obstacles in the open areas
    # Context ("damage zone") distribution, off by default. A latent zone row z is
    # drawn per map; corridors near z are more likely blocked and have debris, and
    # rubble is scattered in the start area around z. Blockage then depends on
    # map-level context, not only on per-route width and debris.
    zone: bool = False
    zone_sd: float = 6.0            # zone width (rows)
    zone_a: float = 0.5             # logit P(blocked) = zone_a + blk_b*w + zone_c*debris + zone_e*g
    zone_c: float = 1.0
    zone_e: float = 4.0
    zone_rubble: tuple = (4, 10)    # rubble cells in the start area around z

    def to_dict(self):
        return asdict(self)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate_map(rng: np.random.Generator, cfg: SimConfig):
    """Returns walls (bool HxW), obstacles (bool HxW), routes (list of dicts), start-area info."""
    H, W = cfg.H, cfg.W
    walls = np.ones((H, W), dtype=bool)
    obstacles = np.zeros((H, W), dtype=bool)

    sw = int(rng.integers(cfg.start_w[0], cfg.start_w[1] + 1))
    gw = int(rng.integers(cfg.goal_w[0], cfg.goal_w[1] + 1))
    walls[1:H - 1, 1:sw + 1] = False                 # start area: cols 1..sw
    walls[1:H - 1, W - 1 - gw:W - 1] = False         # goal area: cols W-1-gw..W-2
    c0, c1 = sw + 1, W - 2 - gw                      # corridor columns, inclusive

    K = int(rng.integers(cfg.n_routes[0], cfg.n_routes[1] + 1))
    band = (H - 4) // K
    z = float(rng.uniform(3, H - 3)) if cfg.zone else None
    routes = []
    for k in range(K):
        w = int(rng.choice(cfg.widths))
        lo, hi = 2 + k * band + 1, 2 + (k + 1) * band - w - 1
        r = int(rng.integers(lo, max(lo, hi) + 1))
        walls[r:r + w, c0:c1 + 1] = False

        if cfg.zone:
            g = float(np.exp(-(((r + (w - 1) / 2) - z) / cfg.zone_sd) ** 2))
            debris = bool(rng.random() < 0.1 + 0.5 * g)
            p = float(_sigmoid(cfg.zone_a + cfg.blk_b * w + cfg.zone_c * debris + cfg.zone_e * g))
        else:
            debris = bool(rng.random() < cfg.debris_prob)
            p = float(_sigmoid(cfg.blk_a + cfg.blk_b * w + cfg.blk_c * debris))
        blocked = bool(rng.random() < p)
        if blocked:
            L = int(rng.integers(cfg.block_len[0], cfg.block_len[1] + 1))
            s = int(rng.integers(c0, c1 - L + 2))
            obstacles[r:r + w, s:s + L] = True
        if debris:
            # a few obstacle cells in the start area just above/below the corridor mouth
            rows = [rr for rr in list(range(r - 3, r)) + list(range(r + w, r + w + 3)) if 1 <= rr <= H - 2]
            for _ in range(int(rng.integers(2, 4))):
                rr = int(rng.choice(rows))
                cc = int(rng.integers(max(1, sw - 2), sw + 1))
                obstacles[rr, cc] = True
        routes.append(dict(row=r, width=w, col0=c0, col1=c1, p_block=p, blocked=blocked, debris=debris,
                           zone_g=g if cfg.zone else None))

    if cfg.zone:                                     # rubble around the zone, start area only
        for _ in range(int(rng.integers(cfg.zone_rubble[0], cfg.zone_rubble[1] + 1))):
            rr = int(np.clip(round(rng.normal(z, cfg.zone_sd / 1.5)), 1, H - 2))
            obstacles[rr, int(rng.integers(1, sw + 1))] = True

    # clutter in the open areas (never inside corridors)
    for _ in range(int(rng.integers(cfg.clutter[0], cfg.clutter[1] + 1))):
        rr = int(rng.integers(1, H - 1))
        cc = int(rng.integers(1, sw)) if rng.random() < 0.5 else int(rng.integers(W - 1 - gw, W - 1))
        obstacles[rr, cc] = True

    obstacles &= ~walls
    return walls, obstacles, routes, dict(start_w=sw, goal_w=gw, zone=z)


def raycast(walls, obstacles, viewpoints, sensor_range, n_rays=360, step=0.3):
    """360-degree ray casting from each viewpoint (row, col).

    Returns (obs_free, obs_occ): cells seen free, and obstacle cells hit.
    Walls are known a priori and never reported as observations.
    """
    H, W = walls.shape
    obs_free = np.zeros_like(walls)
    obs_occ = np.zeros_like(walls)
    angles = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    ts = np.arange(0.0, sensor_range, step)
    dirs = np.stack([np.sin(angles), np.cos(angles)], axis=1)          # (n_rays, 2) in (row, col)
    for (vr, vc) in viewpoints:
        pts = np.array([vr + 0.5, vc + 0.5])[None, None, :] + ts[None, :, None] * dirs[:, None, :]
        ri = np.floor(pts[..., 0]).astype(int)
        ci = np.floor(pts[..., 1]).astype(int)
        inb = (ri >= 0) & (ri < H) & (ci >= 0) & (ci < W)
        ri_c, ci_c = np.clip(ri, 0, H - 1), np.clip(ci, 0, W - 1)
        is_wall = walls[ri_c, ci_c] | ~inb
        is_obs = obstacles[ri_c, ci_c] & inb
        blocking = is_wall | is_obs
        hit_any = blocking.any(axis=1)
        first = np.where(hit_any, blocking.argmax(axis=1), len(ts))   # first blocking step per ray
        before = np.arange(len(ts))[None, :] < first[:, None]
        obs_free[ri_c[before], ci_c[before]] = True
        rows = np.nonzero(hit_any)[0]
        hr, hc = ri_c[rows, first[rows]], ci_c[rows, first[rows]]
        occ_hit = obstacles[hr, hc]
        obs_occ[hr[occ_hit], hc[occ_hit]] = True
    obs_free &= ~obstacles & ~walls
    return obs_free, obs_occ


def sample_episode(rng: np.random.Generator, cfg: SimConfig):
    """One training/eval example: the robot's partial view and the hidden truth."""
    walls, obstacles, routes, info = generate_map(rng, cfg)
    sw = info["start_w"]
    free_start = np.argwhere(~walls[:, :sw + 1] & ~obstacles[:, :sw + 1])
    n_vp = int(rng.integers(cfg.n_viewpoints[0], cfg.n_viewpoints[1] + 1))
    vps = free_start[rng.choice(len(free_start), size=n_vp, replace=False)]
    rng_range = float(rng.uniform(*cfg.sensor_range))
    obs_free, obs_occ = raycast(walls, obstacles, vps, rng_range, cfg.n_rays, cfg.ray_step)
    return dict(walls=walls, obstacles=obstacles, obs_free=obs_free, obs_occ=obs_occ,
                routes=routes, viewpoints=vps, sensor_range=rng_range, **info)


def encode_input(walls, obs_free, obs_occ):
    """4-channel model input: known walls, observed free, observed obstacle, unknown."""
    unknown = ~walls & ~obs_free & ~obs_occ
    return np.stack([walls, obs_free, obs_occ, unknown]).astype(np.uint8)


def routes_to_array(routes):
    arr = -np.ones((MAX_ROUTES, len(ROUTE_FIELDS)), dtype=np.float32)
    for k, r in enumerate(routes):
        arr[k] = [r[f] for f in ROUTE_FIELDS]
    return arr


def route_slices(row, width, col0, col1):
    """Cross-sections of a straight corridor: one (rows, cols) array pair per column."""
    rows = np.arange(int(row), int(row) + int(width))
    return [(rows, np.full_like(rows, c)) for c in range(int(col0), int(col1) + 1)]


def bayes_route_posterior(p_block, row, width, col0, col1, obs_free, obs_occ, block_len=(2, 4)):
    """Exact P(route blocked | observations) for a given prior p_block.

    Uses the generator's block model (length uniform in block_len, position uniform),
    so with the true p_block this is the oracle posterior, and with a constant
    p_block it is the 'fixed prior' baseline that still uses the observations.
    """
    rows = slice(int(row), int(row) + int(width))
    cols = slice(int(col0), int(col1) + 1)
    if obs_occ[rows, cols].any():
        return 1.0
    seen = obs_free[rows, cols].any(axis=0)            # per column: any cell seen free
    n = len(seen)
    csum = np.concatenate([[0], np.cumsum(seen)])
    lik = []
    for L in range(block_len[0], block_len[1] + 1):
        starts = np.arange(0, n - L + 1)
        ok = (csum[starts + L] - csum[starts]) == 0     # block cells all unseen
        lik.append(ok.mean())
    q = float(np.mean(lik))                             # P(obs | blocked)
    return p_block * q / (p_block * q + (1.0 - p_block))
