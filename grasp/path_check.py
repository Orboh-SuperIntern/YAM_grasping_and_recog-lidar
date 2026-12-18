"""Swept-path check against the live merged camera + LiDAR height grid (Figure 1, Action: "Path check with camera +
LiDAR"). **Moves nothing.**

grasp/run_grasp.py's check_segment already refuses a move that brings the arm too close to the flat table plane
(plan.json "floor") or into a fixed keep-out box (GRASP_KEEPOUT_BOXES); both are what was true when the site was set
up, not what the capture just saw. This adds a third refusal: a live obstacle (grasp/lidar_view.View's merged
"fused" height, camera + LiDAR) that reaches up to within the segment's own clearance of the swept arm — something
taller than the plan was made around, such as a second fold, or an object set down on the tarp after the capture.

The grid is the small file grasp/tools/sheet_ridge.py's capture saves next to plan.json (GRID_FILE), from the same
View its ridge / flat pickers already build. run_grasp.py loads it if present and skips this check otherwise (an
older capture, or one with no camera/LiDAR view), so a plan that was never checked against one moves exactly as
before.

The cells the swept path is actually going TO (its end pose's own footprint, dilated by IGNORE_CELLS) are left out
of the check: the arm is meant to stand there (the grasp or touch target), so the live height found there is not a
stray obstacle. Every other cell under the path counts if it reaches within the segment's own clearance — the same
`min_h` check_segment already uses against the flat table, so there is one clearance, not two.

Today: real-robot verification is open (Figure 1); this module only has the fixed-grid unit tests in
tests/test_path_check.py.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from grasp import lidar_fuse as lf

GRID_FILE = "path_grid.npz"
IGNORE_CELLS = 2     # dilation (cells) of the end pose's own footprint left out of the check


@dataclass
class HeightGrid:
    lo: np.ndarray
    cell: float
    shape: tuple          # (rows, cols)
    fused: np.ndarray     # per-cell top height above the table plane [m] (NaN = unknown)
    n_t: np.ndarray
    d_t: float
    lidar_ok: bool


def save(view, cap_dir: str, name: str = GRID_FILE) -> str:
    """The merged height grid from a built grasp.lidar_view.View, next to a capture's plan.json."""
    out = os.path.join(cap_dir, name)
    np.savez_compressed(out, lo=view.lo, cell=view.cell, shape=np.asarray(view.shape, int),
                        fused=view.f["fused"].astype(np.float32), n_t=view.n_t, d_t=view.d_t,
                        lidar_ok=view.lidar_ok)
    return out


def load(cap_dir: str, name: str = GRID_FILE) -> HeightGrid | None:
    """The grid saved by save(), or None when this capture has none (an older capture, or no camera/LiDAR view)."""
    p = os.path.join(cap_dir, name)
    if not os.path.isfile(p):
        return None
    z = np.load(p)
    return HeightGrid(z["lo"], float(z["cell"]), tuple(int(v) for v in z["shape"]), z["fused"], z["n_t"],
                      float(z["d_t"]), bool(z["lidar_ok"]))


def footprint(grid: HeightGrid, P: np.ndarray, dilate: int = 0) -> set:
    """Flat grid cells under points P (base frame, only x, y used), grown by `dilate` cells on every side."""
    idx, ok = lf.cell_index(P[:, :2], grid.lo, grid.shape, grid.cell)
    cells = set(idx.tolist())
    if dilate and cells:
        rows, cols = np.divmod(np.array(sorted(cells)), grid.shape[1])
        for dr in range(-dilate, dilate + 1):
            for dc in range(-dilate, dilate + 1):
                rr, cc = rows + dr, cols + dc
                m = (rr >= 0) & (rr < grid.shape[0]) & (cc >= 0) & (cc < grid.shape[1])
                cells.update((rr[m] * grid.shape[1] + cc[m]).tolist())
    return cells


def obstacle_near(grid: HeightGrid, P: np.ndarray, clearance: float, ignore: set = frozenset()):
    """The worst live obstacle within `clearance` [m] of any point in P (base frame), outside the `ignore` cells
    (module docstring), or None: (xy [m], the obstacle's height above the table [m], the point's own height [m])."""
    idx, ok = lf.cell_index(P[:, :2], grid.lo, grid.shape, grid.cell)
    if not np.any(ok):
        return None
    h_pt = P @ grid.n_t + grid.d_t
    h_obs = np.full(len(P), np.nan)
    h_obs[ok] = grid.fused.flat[idx]
    skip = np.zeros(len(P), bool)
    skip[ok] = [i in ignore for i in idx]
    bad = ok & ~skip & np.isfinite(h_obs) & (h_obs > h_pt - clearance)
    if not np.any(bad):
        return None
    margin = np.where(bad, h_obs - h_pt, -np.inf)
    i = int(np.argmax(margin))
    return P[i, :2].copy(), float(h_obs[i]), float(h_pt[i])


def swept_obstacle(grid: HeightGrid, ik, qa, qb, clearance: float, n: int = 20, ignore_dilate: int = IGNORE_CELLS):
    """The worst live obstacle (module docstring) under the arm (grasp.plan.arm_points) swept from qa to qb at `n`
    steps, with `clearance` [m] (the same margin check_segment already uses against the flat table), or None."""
    from grasp.plan import arm_points
    ignore = footprint(grid, arm_points(ik, qb), ignore_dilate)
    worst = None
    for s in np.linspace(0, 1, n):
        q = qa + (qb - qa) * s
        hit = obstacle_near(grid, arm_points(ik, q), clearance, ignore)
        if hit is not None and (worst is None or hit[1] - hit[2] > worst[1] - worst[2]):
            worst = hit
    return worst
