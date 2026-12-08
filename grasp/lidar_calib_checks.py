"""Checks of a LiDAR -> base calibration against the stand camera (2026-12-08, Sun, LiDAR plan step P1). No hardware.

Why not just compare object centres: the camera sees the objects from above, the LiDAR from low and to the side, so
each sees a different part of every object and the centres of what they see differ by 1-2 cm even when the
calibration is right (12-08: every LiDAR top centre sat 1-2 cm towards the LiDAR). The checks here compare the same
surfaces instead:
- face_residuals: signed distance of LiDAR points to the camera's surface, grouped by which way the surface faces.
  A calibration offset shows up as the same sign on opposite faces; noise averages out.
- cylinder_axes: a cylinder's axis from a circle fit is the same whichever side a sensor sees (for information:
  on 12-08 the LiDAR read a 4 cm dowel ~1 cm short, more than its error on flat faces).
- information: is every direction of the 6-DoF pose pinned down by the scene (a bare table leaves yaw and x/y free).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from grasp.lidar_calib import CELL, grid, in_mask

FACES = {"top": (2, +1), "faces -y": (1, -1), "faces +y": (1, +1), "faces -x": (0, -1), "faces +x": (0, +1)}


def information(src_base: np.ndarray, dst: np.ndarray, normals: np.ndarray, max_dist: float) -> dict:
    """Eigenvalues of the point-to-plane information matrix (rotation part scaled by the RMS radius, so all six are in
    m^2 per point). A direction with ~0 information (ratio min/max < 1e-3) is not fixed by the scene."""
    dist, idx = cKDTree(dst).query(src_base, distance_upper_bound=max_dist)
    ok = np.isfinite(dist)
    p, n = src_base[ok], normals[idx[ok]]
    c = p.mean(0)
    L = float(np.sqrt(((p - c) ** 2).sum(1).mean()))
    J = np.hstack([np.cross(p - c, n) / L, n])
    w, v = np.linalg.eigh(J.T @ J / max(len(J), 1))
    return {"eig": w.tolist(), "ratio": float(w[0] / w[-1]), "weakest": v[:, 0].round(3).tolist(), "radius_m": L,
            "n": int(ok.sum())}


def match_objects(a: list[dict], b: list[dict], max_d: float = 0.08) -> list[dict]:
    """Pair each object of a with the nearest of b (top centres, x/y) within max_d."""
    pairs = []
    for oa in a:
        if not b:
            break
        d = [np.linalg.norm(oa["top"][:2] - ob["top"][:2]) for ob in b]
        j = int(np.argmin(d))
        if d[j] < max_d:
            ob = b[j]
            pairs.append({"cam": oa["top"].round(4).tolist(), "lidar": ob["top"].round(4).tolist(),
                          "dxy_m": float(d[j]), "dz_m": float(ob["top"][2] - oa["top"][2]),
                          "height_m": round(oa["height"], 3)})
    return pairs


def face_residuals(lidar_base: np.ndarray, cam_base: np.ndarray, cam_pos: np.ndarray, keep, table_z: float,
                   min_points: int = 100) -> dict:
    """Median signed distance [m] of LiDAR points (5 mm voxels) to the camera's surface (4 mm voxels, normals towards
    the camera; + = LiDAR in front of it), per face direction. `keep(points) -> mask` selects the area compared.
    Side faces count only above table_z + 3 cm. Groups with fewer than min_points are left out."""
    import open3d as o3d

    def pcd(p):
        return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(p, np.float64)))

    c = pcd(cam_base[keep(cam_base)]).voxel_down_sample(0.004)
    c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.015, max_nn=30))
    c.orient_normals_towards_camera_location(np.asarray(cam_pos, np.float64))
    cp, cn = np.asarray(c.points), np.asarray(c.normals)
    lp = np.asarray(pcd(lidar_base[keep(lidar_base)]).voxel_down_sample(0.005).points)
    if len(cp) == 0 or len(lp) == 0:
        return {}
    d, i = cKDTree(cp).query(lp, distance_upper_bound=0.03)
    ok = np.isfinite(d)
    s = np.einsum("ij,ij->i", lp[ok] - cp[i[ok]], cn[i[ok]])
    n, z = cn[i[ok]], lp[ok, 2]
    out = {}
    for name, (ax, sign) in FACES.items():
        m = sign * n[:, ax] > (0.85 if ax == 2 else 0.8)
        if ax != 2:
            m &= z > table_z + 0.03
        if m.sum() >= min_points:
            out[name] = {"n": int(m.sum()), "median_m": float(np.median(s[m])), "mean_m": float(np.mean(s[m]))}
    return out


def _circle(xy: np.ndarray, r: float | None = None, scale: float = 0.004):
    """Geometric circle fit (robust): (centre, radius, residuals). With r given only the centre is fitted."""
    c0 = xy.mean(0)
    if r is None:
        f = least_squares(lambda p: np.hypot(*(xy - p[:2]).T) - p[2], [*c0, 0.03], loss="soft_l1", f_scale=scale)
        return f.x[:2], float(f.x[2]), f.fun
    f = least_squares(lambda p: np.hypot(*(xy - p).T) - r, c0, loss="soft_l1", f_scale=scale)
    return f.x, r, f.fun


def cylinder_axes(cam_base: np.ndarray, lidar_base: np.ndarray, table_z: float, mask_lo, slab=(0.03, 0.10),
                  r_range=(0.01, 0.08), max_resid: float = 0.003) -> list[dict]:
    """Upright cylinders: in a thin slab above the table (below anything hanging over them), camera blobs whose points
    fit a circle within max_resid; the LiDAR's points around each are fitted with the camera's radius."""
    mask, lo = mask_lo

    def in_slab(p):
        return (p[:, 2] > table_z + slab[0]) & (p[:, 2] < table_z + slab[1]) & in_mask(p[:, :2], mask, lo)

    cs, ls = cam_base[in_slab(cam_base)], lidar_base[in_slab(lidar_base)]
    if len(cs) == 0:
        return []
    lab, n = ndimage.label(grid(cs[:, :2], lo, mask.shape) > 0)
    ij = np.floor((cs[:, :2] - lo) / CELL).astype(int)
    cl = lab[ij[:, 1], ij[:, 0]]
    out = []
    for k in range(1, n + 1):
        c = cs[cl == k]
        if len(c) < 200:
            continue
        cc, rr, f = _circle(c[:, :2])
        if not (r_range[0] < rr < r_range[1]) or np.median(np.abs(f)) > max_resid:
            continue
        near = ls[np.hypot(*(ls[:, :2] - cc).T) < rr + 0.03]
        if len(near) < 50:
            continue
        lcc, _, lf = _circle(near[:, :2], rr, 0.008)
        out.append({"camera_axis": cc.round(4).tolist(), "radius_m": round(rr, 4), "lidar_axis": lcc.round(4).tolist(),
                    "diff_m": float(np.linalg.norm(lcc - cc)), "camera_resid_m": float(np.median(np.abs(f))),
                    "lidar_resid_m": float(np.median(np.abs(lf))), "lidar_points": len(near)})
    return out
