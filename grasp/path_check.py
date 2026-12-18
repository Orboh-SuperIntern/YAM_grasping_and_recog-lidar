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

2026-12-18, first real-robot check: the saved grid blocked the very first segment of a real plan, on a 274 mm
"obstacle" that turned out to be the arm's own gripper, hanging into the stand camera's view (captures are taken
with the arm at GRASP_REST, grasp/capture.py, but REST still leaves it in frame). save(..., mask_arm=True) now
clears the cells under the arm's own body at rest (grasp/arm_model.py + the URDF) before saving, so this is no
longer read back as a stray obstacle; tests/test_path_check.py's ArmMaskTest checks this against the real IK.

Same day, second real check: with the arm's body masked, a 254 mm obstacle remained at the wrist — the wrist
camera housing, bolted on but not part of the URDF's visual meshes, so grasp/arm_model.py's ArmModel never samples
it. WRIST_CAM_OFFSET is its centre in link5's frame (found from that one real reading, not from a drawing), masked
by the same rest-pose call as a generous sphere; a change to the housing or its mount needs a new offset here.
WRIST_CAM_RADIUS covers the housing and the first stretch of its cable; a fresh capture that same evening still
blocked once, further along the cable's loop.

**Known limitation**, not fixed tonight: the wrist camera's cable is loose, not a rigid part of the arm, so its
far reach drapes differently every time it is coiled — no fixed offset from a link can cover it in general.
Masking only handles what is rigidly fixed to the arm (its body, the camera housing close to its mount); a long
loose cable near the workspace either needs it taped down close to the mount, or real-robot checking that runs
with it genuinely out of the camera's view.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from grasp import lidar_fuse as lf

GRID_FILE = "path_grid.npz"
IGNORE_CELLS = 2     # dilation (cells) of the end pose's own footprint left out of the check
ARM_MASK_CELLS = 3   # dilation (cells) of the arm's own rest-pose footprint left out of a saved grid (mask_arm=True)
WRIST_CAM_LINK = "link5"
WRIST_CAM_OFFSET = np.array([-0.040, 0.180, 0.055])   # the wrist camera housing's centre, link5's frame (module docstring)
WRIST_CAM_RADIUS = 0.10   # [m] generous half-size of the housing + its (flexing) cable loop
_arm_model = None    # built once (samples every link's mesh): grasp.arm_model.ArmModel


@dataclass
class HeightGrid:
    lo: np.ndarray
    cell: float
    shape: tuple          # (rows, cols)
    fused: np.ndarray     # per-cell top height above the table plane [m] (NaN = unknown)
    n_t: np.ndarray
    d_t: float
    lidar_ok: bool


def _arm_rest_cells(grid: HeightGrid, dilate: int = ARM_MASK_CELLS) -> set:
    """Grid cells under the arm's own body at GRASP_REST (grasp/arm_model.py + the URDF), grown by `dilate` cells.
    Needs pinocchio (grasp/arm_model.py's IK); only called from save()'s mask_arm=True."""
    global _arm_model
    if _arm_model is None:
        from grasp.arm_model import ArmModel
        _arm_model = ArmModel()
    from grasp import arm as armcfg
    q = np.deg2rad(armcfg.rest_deg())
    P, _, _ = _arm_model.points(q)
    cells = footprint(grid, P, dilate)
    T5 = _arm_model.link_T(q, WRIST_CAM_LINK)
    cam = T5[:3, :3] @ WRIST_CAM_OFFSET + T5[:3, 3]
    cells |= footprint(grid, cam[None, :], int(np.ceil(WRIST_CAM_RADIUS / grid.cell)))
    return cells


def save(view, cap_dir: str, name: str = GRID_FILE, mask_arm: bool = False) -> str:
    """The merged height grid from a built grasp.lidar_view.View, next to a capture's plan.json. mask_arm=True (needs
    pinocchio) clears the cells under the arm's own body at rest first (module docstring, 2026-12-18): leave it off
    only where ArmModel can't be built (e.g. a test with no pinocchio)."""
    fused = view.f["fused"].astype(np.float32)
    if mask_arm:
        shape = tuple(int(v) for v in view.shape)
        cells = _arm_rest_cells(HeightGrid(view.lo, view.cell, shape, fused, view.n_t, view.d_t, view.lidar_ok))
        if cells:
            fused = fused.copy()
            fused.flat[list(cells)] = np.nan
    out = os.path.join(cap_dir, name)
    np.savez_compressed(out, lo=view.lo, cell=view.cell, shape=np.asarray(view.shape, int),
                        fused=fused, n_t=view.n_t, d_t=view.d_t, lidar_ok=view.lidar_ok)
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
