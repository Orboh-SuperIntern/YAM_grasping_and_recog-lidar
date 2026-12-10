"""LiDAR -> arm base calibration against the stand D435i (2026-12-08, Sun, LiDAR plan step P1). No ROS, no hardware.

T_base_lidar maps RS-Airy points (LiDAR frame) into the arm base frame, the frame of grasp/config/T_base_cam.json
(hand-eye). The camera's depth already gives the scene in base coordinates, so the LiDAR is registered onto it:

1. level: the table is the biggest horizontal plane below the LiDAR (horizontal = within 10 deg of IMU gravity).
   Turning its normal onto base +z and putting it at the camera's table height fixes roll, pitch and z.
2. yaw + x/y: the objects standing on the table (2-45 cm above it) in both clouds, as top-face centres and heights;
   pairs of camera objects are matched to pairs of LiDAR objects of similar height and spacing, and the candidate
   that lines up the most objects wins. (Correlating top-down maps failed on 12-08: the camera sees the objects from
   above, the LiDAR mostly their near faces, and the LiDAR's "table" includes every desk of that height in the room.)
3. ICP: Open3D point-to-plane, LiDAR (voxel-averaged, so its ~1 cm noise averages out) onto the camera cloud with its
   normals, only inside the camera's table area, coarse to fine (2 cm -> 1 cm -> 5 mm voxels), Tukey kernel.
4. checks: ICP inlier RMS; degeneracy (eigenvalues of the 6x6 point-to-plane information matrix: a bare table leaves
   yaw and x/y free); the LiDAR's table against the camera's (height, tilt); the tops of the objects in both clouds.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

BAND = (0.02, 0.45)        # "stands on the table": this high above it [m]
CELL = 0.01                # top-down map cell [m]


def ransac_plane(p: np.ndarray, rng: np.random.Generator, iters: int = 400, tol: float = 0.015):
    """Largest plane n.x + d = 0 (|n| = 1) in p. Returns (n, d, inlier mask), refined by least squares."""
    best = np.zeros(len(p), bool)
    for _ in range(iters):
        s = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs(p @ n - n @ s[0]) < tol
        if inl.sum() > best.sum():
            best = inl
    c, n = plane_fit(p[best])
    return n, float(-n @ c), np.abs((p - c) @ n) < tol


def plane_fit(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares plane through p: (centroid, unit normal = smallest eigenvector of the 3x3 scatter)."""
    c = p.mean(0)
    x = p - c
    return c, np.linalg.eigh(x.T @ x)[1][:, 0]


def rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking direction a onto direction b (normalised here).

    Axis-angle (Rodrigues) with a unit axis, so the result is a proper rotation at any angle. The shorter form
    I + K + K^2 / (1 + a.b) divides by ~0 near 180 deg: on 12-10, with the LiDAR dome straight down (a.b = -0.9986),
    a 1.7e-5 error in |a| became a 5 % stretch in the calibration."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.clip(a @ b, -1.0, 1.0))
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        p = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])   # any axis perpendicular to a
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)                                 # 180 deg about p
    k = v / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def rt(R: np.ndarray, t) -> np.ndarray:
    """4x4 from rotation and translation."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Transform (N, 3) points."""
    return p @ T[:3, :3].T + T[:3, 3]


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def horizontal_planes(p: np.ndarray, up: np.ndarray, rng: np.random.Generator, below: bool, n_sample: int = 150_000,
                      tol: float = 0.015, max_tilt_deg: float = 10.0) -> list:
    """Every plane within max_tilt_deg of horizontal (and below the origin if `below`), biggest first, each refit on
    all of p. Returns a list of (n pointing up, d, inlier mask over p)."""
    q = p[rng.choice(len(p), min(n_sample, len(p)), replace=False)]
    found, rest = [], q
    for _ in range(6):
        if len(rest) < 500:
            break
        n, d, inl = ransac_plane(rest, rng, tol=tol)
        if inl.sum() < 0.02 * len(q):
            break
        if n @ up < 0:
            n, d = -n, -d
        tilt = np.degrees(np.arccos(np.clip(n @ up, -1, 1)))
        if tilt < max_tilt_deg and (d > 0.05 or not below):
            found.append((n, d, int(inl.sum())))
        rest = rest[~inl]
    out = []
    for n, d, _ in sorted(found, key=lambda f: -f[2]):
        near = np.abs(p @ n + d) < tol         # refit on all points near the plane
        c, n2 = plane_fit(p[near])
        n2 = n2 if n2 @ n > 0 else -n2
        out.append((n2, float(-n2 @ c), np.abs((p - c) @ n2) < tol))
    return out


def horizontal_plane(p: np.ndarray, up: np.ndarray, rng: np.random.Generator, below: bool, n_sample: int = 150_000,
                     tol: float = 0.015, max_tilt_deg: float = 10.0):
    """Biggest plane within max_tilt_deg of horizontal (and below the origin if `below`), refit on all of p.
    Returns (n pointing up, d, inlier mask over p) or None."""
    planes = horizontal_planes(p, up, rng, below, n_sample, tol, max_tilt_deg)
    return planes[0] if planes else None


def level(n: np.ndarray, d: float, table_z: float) -> np.ndarray:
    """T turning plane n.x + d = 0 (n up, sensor d above it) into z = table_z. Yaw and x/y stay to be found."""
    return rt(rot_between(n, np.array([0, 0, 1.0])), [0, 0, table_z + d])


def grid(xy: np.ndarray, lo: np.ndarray, shape: tuple[int, int], cell: float = CELL) -> np.ndarray:
    """Binary top-down map (rows = y, cols = x) of the points falling inside it."""
    ij = np.floor((xy - lo) / cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < shape[0])
    g = np.zeros(shape, np.float32)
    g[ij[ok, 1], ij[ok, 0]] = 1.0
    return g


def table_mask(table_xy: np.ndarray, cell: float = CELL, pad: float = 0.03):
    """Where the camera sees the table, objects' shadows filled in: (mask, lo). Used to crop both clouds."""
    lo = table_xy.min(0) - pad
    shape = tuple((np.ceil((table_xy.max(0) + pad - lo) / cell)).astype(int)[::-1])
    m = ndimage.binary_closing(grid(table_xy, lo, shape, cell) > 0, iterations=8)
    return ndimage.binary_fill_holes(m), lo


def in_mask(xy: np.ndarray, mask: np.ndarray, lo: np.ndarray, cell: float = CELL) -> np.ndarray:
    ij = np.floor((xy - lo) / cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < mask.shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < mask.shape[0])
    out = np.zeros(len(xy), bool)
    out[ok] = mask[ij[ok, 1], ij[ok, 0]]
    return out


def match_layout(cam: list[dict], lid: list[dict], h_tol: float = 0.04, d_tol: float = 0.04,
                 in_tol: float = 0.05) -> dict | None:
    """Yaw + x/y putting the LiDAR's objects (levelled frame) onto the camera's (base): every pair of camera objects
    against every pair of LiDAR objects of similar heights and spacing gives one candidate; the candidate lining up
    the most objects wins (then the smallest residual), refined on its matches. "second" = matches of the best
    candidate that differs by > 10 deg or > 10 cm (ambiguity). Clutter seen by the LiDAR only is simply unmatched."""
    C = np.array([o["top"][:2] for o in cam]); Hc = np.array([o["height"] for o in cam])
    Lx = np.array([o["top"][:2] for o in lid]); Hl = np.array([o["height"] for o in lid])
    cands = []
    for i in range(len(C)):
        for j in range(i + 1, len(C)):
            dc = C[j] - C[i]
            if np.linalg.norm(dc) < 0.10:
                continue
            for k in range(len(Lx)):
                if abs(Hc[i] - Hl[k]) > h_tol:
                    continue
                for m in range(len(Lx)):
                    dl = Lx[m] - Lx[k]
                    if m == k or abs(Hc[j] - Hl[m]) > h_tol or abs(np.linalg.norm(dc) - np.linalg.norm(dl)) > d_tol:
                        continue
                    yaw = np.arctan2(dc[1], dc[0]) - np.arctan2(dl[1], dl[0])
                    R = rot_z(yaw)[:2, :2]
                    t = (C[i] + C[j]) / 2 - R @ (Lx[k] + Lx[m]) / 2
                    pairs = _pairs(C, Hc, Lx @ R.T + t, Hl, in_tol, h_tol)
                    cands.append((len(pairs), -sum(p[2] for p in pairs), yaw, t, pairs))
    if not cands:
        return None
    cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
    n, _, yaw, t, pairs = cands[0]
    if n >= 2:                                   # least-squares 2-D fit on the matched objects
        a, b = C[[p[0] for p in pairs]], Lx[[p[1] for p in pairs]]
        ca, cb = a.mean(0), b.mean(0)
        u, _, vt = np.linalg.svd((b - cb).T @ (a - ca))
        R = (u @ vt).T
        if np.linalg.det(R) < 0:
            R = (u @ np.diag([1, -1]) @ vt).T
        yaw, t = float(np.arctan2(R[1, 0], R[0, 0])), ca - R @ cb
    far = [c[0] for c in cands[1:] if abs((np.degrees(c[2] - yaw) + 180) % 360 - 180) > 10
           or np.linalg.norm(c[3] - t) > 0.10]
    return {"yaw": float(yaw), "t": np.asarray(t, float), "matched": n, "second": max(far) if far else 0,
            "pairs": [(int(p[0]), int(p[1])) for p in pairs], "candidates": len(cands)}


def layout_from_prior(T_prior: np.ndarray, T0: np.ndarray, up: np.ndarray, cam: list[dict], lid: list[dict],
                      h_tol: float = 0.04, in_tol: float = 0.10) -> dict:
    """Yaw + x/y from an earlier T_base_lidar, for when match_layout fails after the LiDAR was nudged.

    The earlier rotation is first turned by the smallest rotation that takes today's IMU "up" onto the earlier one
    (tilt from the IMU; yaw and position kept), then expressed relative to today's levelled frame T0. ICP refines it
    and its shift is still checked against LIMITS, so a wrong prior fails the checks instead of passing silently."""
    up_old = T_prior[:3, :3].T @ np.array([0, 0, 1.0])
    R = T_prior[:3, :3] @ rot_between(up, up_old)
    M = rt(R, T_prior[:3, 3]) @ np.linalg.inv(T0)
    yaw = float(np.arctan2(M[1, 0], M[0, 0]))
    t = M[:2, 3].copy()
    C = np.array([o["top"][:2] for o in cam]).reshape(-1, 2); Hc = np.array([o["height"] for o in cam])
    Lx = np.array([o["top"][:2] for o in lid]).reshape(-1, 2); Hl = np.array([o["height"] for o in lid])
    pairs = _pairs(C, Hc, Lx @ rot_z(yaw)[:2, :2].T + t, Hl, in_tol, h_tol) if len(C) and len(Lx) else []
    return {"yaw": yaw, "t": t, "matched": len(pairs), "second": 0, "pairs": [(int(i), int(k)) for i, k, _ in pairs],
            "candidates": 0, "source": "prior",
            "tilt_change_deg": float(np.degrees(np.arccos(np.clip(up @ up_old, -1, 1))))}


def _pairs(C, Hc, Lt, Hl, in_tol, h_tol):
    """Greedy one-to-one matches (camera index, LiDAR index, distance) within in_tol and h_tol."""
    out, used = [], set()
    d = np.linalg.norm(C[:, None, :] - Lt[None, :, :], axis=2)
    for i, k in sorted(np.ndindex(d.shape), key=lambda ik: d[ik]):
        if d[i, k] > in_tol:
            break
        if i in {p[0] for p in out} or k in used or abs(Hc[i] - Hl[k]) > h_tol:
            continue
        out.append((i, k, float(d[i, k])))
        used.add(k)
    return out


def _pcd(p: np.ndarray):
    import open3d as o3d
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(p, np.float64)))


def icp(src: np.ndarray, dst: np.ndarray, T0: np.ndarray, crop, stages=((0.02, 0.06), (0.01, 0.03), (0.005, 0.015))):
    """Point-to-plane ICP of src (LiDAR frame) onto dst (base), coarse to fine. `crop(points_base) -> mask` keeps src
    points inside the camera's area at every stage. Returns (T, info) with fitness/rmse of the last stage."""
    import open3d as o3d
    reg = o3d.pipelines.registration
    T = T0.copy()
    for voxel, maxd in stages:
        s = _pcd(src[crop(apply(T, src))]).voxel_down_sample(voxel)
        d = _pcd(dst).voxel_down_sample(voxel)
        d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3 * voxel, max_nn=30))
        r = reg.registration_icp(s, d, maxd, T, reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=maxd)),
                                 reg.ICPConvergenceCriteria(max_iteration=80))
        T = np.asarray(r.transformation)
    ev = reg.evaluate_registration(s, d, maxd, T)
    return T, {"fitness": float(ev.fitness), "rmse": float(ev.inlier_rmse), "voxel": voxel, "max_dist": maxd,
               "n_src": len(s.points), "src": np.asarray(s.points), "dst": np.asarray(d.points),
               "dst_normals": np.asarray(d.normals)}


def objects(p_base: np.ndarray, table_z: float, mask_lo, min_cells: int = 15, top_band: float = 0.015) -> list[dict]:
    """Things standing on the table (inside the camera's table area), as 2-D connected blobs: centre of the top face
    (points within top_band of the 95th-percentile height) and height."""
    mask, lo = mask_lo
    q = p_base[(p_base[:, 2] > table_z + BAND[0]) & (p_base[:, 2] < table_z + BAND[1]) & in_mask(p_base[:, :2], mask, lo)]
    if len(q) == 0:
        return []
    g = grid(q[:, :2], lo, mask.shape)
    lab, n = ndimage.label(ndimage.binary_dilation(g > 0, iterations=1))
    ij = np.floor((q[:, :2] - lo) / CELL).astype(int)
    pl = lab[ij[:, 1], ij[:, 0]]
    out = []
    for k in range(1, n + 1):
        r = q[pl == k]
        if (g * (lab == k)).sum() < min_cells:
            continue
        top = np.percentile(r[:, 2], 95)
        t = r[r[:, 2] > top - top_band]
        out.append({"top": t.mean(0), "height": float(top - table_z), "n": len(r), "cells": int((g * (lab == k)).sum())})
    return out


# table_tilt_deg was 0.5 in the plan; 1.0 since 12-08: three good captures gave 0.45-0.61 deg, and the camera's own
# table plane moves that much (0.64-0.83 deg from base z between captures, 0.4 deg in the hand-eye). 1 deg = ~5 mm
# of height difference at the edge of the camera's table area.
LIMITS = {"icp_rmse_m": 0.010, "information_ratio": 1e-3, "table_dz_m": 0.005, "table_tilt_deg": 1.0,
          "face_bias_m": 0.010, "objects_matched": 3, "icp_shift_m": 0.05,
          "rigid": 1e-6}   # max |R^T R - I|: the result must be a proper rotation (12-10: a 5 % stretch got through)
MIN_OBJECT_HEIGHT = 0.05   # layout matching ignores lower blobs (on 12-08 depth holes split objects into low pieces)


class CalibrationError(RuntimeError):
    pass


def shared_table(pb: np.ndarray, cmask, table_z: float, arm_radius: float, rng: np.random.Generator,
                 band: float = 0.04, tol: float = 0.01):
    """The table plane in points pb (base frame) where the camera sees the table: inside its table mask, within band
    of table_z, away from the arm. Returns (centre, upward normal, inliers) or None."""
    q = pb[in_mask(pb[:, :2], *cmask) & (np.abs(pb[:, 2] - table_z) < band) & (np.hypot(pb[:, 0], pb[:, 1]) > arm_radius)]
    if len(q) < 500:
        return None
    _, _, inl = ransac_plane(q, rng, tol=tol)
    c, n = plane_fit(q[inl])
    return c, (n if n[2] > 0 else -n), int(inl.sum())


def calibrate(cam_base: np.ndarray, lidar: np.ndarray, up: np.ndarray, cam_pos: np.ndarray, seed: int = 0,
              max_range: float = 2.5, arm_radius: float = 0.22, T_prior: np.ndarray | None = None) -> dict:
    """T_base_lidar from the camera's points in base (cam_pos = camera centre in base), the LiDAR's points and IMU
    "up" (LiDAR frame). Points within arm_radius of the base's z axis (the folded arm at rest: the two sensors see
    different sides of it) are left out of ICP and the checks. If the object layout cannot be matched and T_prior
    (an earlier T_base_lidar) is given, ICP starts from T_prior re-levelled by the IMU (layout_from_prior); the
    result's layout["source"] says which start was used. Returns the transform, every intermediate number and
    the checks against LIMITS (grasp/lidar_calib_checks.py); raises CalibrationError when a step finds nothing."""
    from grasp import lidar_calib_checks as chk

    rng = np.random.default_rng(seed)
    up = np.asarray(up, float) / np.linalg.norm(up)
    ct = horizontal_plane(cam_base, np.array([0, 0, 1.0]), rng, below=False)
    if ct is None:
        raise CalibrationError("no table plane in the camera's points")
    n_c, _, inl_c = ct
    c0 = cam_base[inl_c].mean(0)
    table_z = float(c0[2])
    cmask = table_mask(cam_base[inl_c, :2])
    r = np.linalg.norm(lidar, axis=1)
    L = lidar[(r > 0.25) & (r < 4.0)]
    cands = horizontal_planes(L, up, rng, below=True)
    if not cands:
        raise CalibrationError("no horizontal plane below the LiDAR (is the table in its view? is 'up' right?)")
    cam_objs = objects(cam_base, table_z, cmask)
    # The folded arm is left out of the layout match as it is of ICP and the checks (12-10: the camera found it as
    # 1-2 "objects" at the base, which gave the match a second, equally good layout).
    cam_tall = [o for o in cam_objs if o["height"] >= MIN_OBJECT_HEIGHT and np.hypot(*o["top"][:2]) > arm_radius]

    def crop(pb: np.ndarray) -> np.ndarray:
        return (in_mask(pb[:, :2], *cmask) & (pb[:, 2] > table_z - 0.03) & (pb[:, 2] < table_z + BAND[1] + 0.05)
                & (np.hypot(pb[:, 0], pb[:, 1]) > arm_radius))

    def solve(n_pl: np.ndarray, d_pl: float, inl_pl: np.ndarray):
        """Level on the given LiDAR plane, match the layout (or the prior), ICP. None when nothing lines up."""
        T0 = level(n_pl, d_pl, table_z)
        Ll = apply(T0, L)
        near = np.hypot(Ll[:, 0], Ll[:, 1]) < max_range
        lid_objs = objects(Ll[near], table_z, table_mask(Ll[inl_pl & near, :2]))
        lid_tall = [o for o in lid_objs if o["height"] >= MIN_OBJECT_HEIGHT]
        m = match_layout(cam_tall, lid_tall)
        if m is not None:
            m["source"] = "layout"
        if (m is None or m["matched"] < LIMITS["objects_matched"]) and T_prior is not None:
            m = layout_from_prior(np.asarray(T_prior, float), T0, up, cam_tall, lid_tall)
        if m is None or (m["source"] == "layout" and m["matched"] < LIMITS["objects_matched"]):
            return None, m, lid_objs
        T1 = rt(rot_z(m["yaw"]), [m["t"][0], m["t"][1], 0.0]) @ T0
        T, info = icp(L, cam_base[crop(cam_base)], T1, crop)
        return (T1, T, info), m, lid_objs

    # Pass 1 levels on each horizontal plane under the LiDAR in turn and keeps the one whose objects line up best:
    # the biggest is not always the table under the objects (12-10: in the fixture the biggest was a surface 5 cm
    # above the table right under the LiDAR, 5-7 deg tilted, and the table was the 2nd or 3rd plane).
    # Pass 2 levels on the table where the camera sees it (found in pass 1's LiDAR points) and solves again.
    best = None
    for n_k, d_k, inl_k in cands:
        res_k, m_k, objs_k = solve(n_k, d_k, inl_k)
        if best is None and res_k is None:
            m, lid_objs = m_k, objs_k                    # for the error message if no plane works
        if res_k is not None:
            score = (m_k["matched"], -res_k[2]["rmse"])
            if best is None or score > best[0]:
                best = (score, res_k, m_k, objs_k, (n_k, d_k))
    res = None if best is None else best[1]
    if res is None:
        raise CalibrationError(f"the LiDAR's objects do not line up with the camera's ({0 if m is None else m['matched']}"
                               f" matched of {len(cam_objs)} camera / {len(lid_objs)} LiDAR objects). If the camera's depth "
                               "has holes (capture prints the valid fraction), capture again; otherwise put 3-5 objects of "
                               "different heights (5-30 cm) spread over the camera's view, visible to both")
    _, res, m, lid_objs, (n_l, d_l) = best
    plane_rank = [i for i, c in enumerate(cands) if c[0] is n_l][0] + 1
    passes, levelling_fix = 1, 0.0
    st = shared_table(apply(res[1], L), cmask, table_z, arm_radius, rng)
    if st is not None:
        R1, t1 = res[1][:3, :3], res[1][:3, 3]
        n2 = R1.T @ st[1]                                   # the shared table in the LiDAR frame
        n2 /= np.linalg.norm(n2)
        d2 = float(-n2 @ (R1.T @ (st[0] - t1)))
        levelling_fix = float(np.degrees(np.arccos(np.clip(abs(n2 @ n_l), -1, 1))))
        res2, m2, lid_objs2 = solve(n2, d2, np.abs(L @ n2 + d2) < 0.015)
        if res2 is not None:
            res, m, lid_objs, passes = res2, m2, lid_objs2, 2
            n_l, d_l = n2, d2
    T1, T, info = res
    rigid = float(np.abs(T[:3, :3].T @ T[:3, :3] - np.eye(3)).max())
    shift = float(np.linalg.norm(T[:3, 3] - T1[:3, 3]))   # large = ICP had to fix a wrong layout match
    Lb = apply(T, L)
    inf = chk.information(apply(T, info["src"]), info["dst"], info["dst_normals"], info["max_dist"])
    st = shared_table(Lb, cmask, table_z, arm_radius, rng)
    if st is None:
        raise CalibrationError("the LiDAR sees no table where the camera does (after alignment)")
    c1, n1, n_tb = st
    dz = float(c1[2] - (n1[0] * (c0[0] - c1[0]) + n1[1] * (c0[1] - c1[1])) / n1[2] - table_z)
    tilt = float(np.degrees(np.arccos(np.clip(n1 @ n_c, -1, 1))))
    faces = chk.face_residuals(Lb, cam_base, cam_pos, lambda p: crop(p) & (p[:, 2] > table_z - 0.01), table_z)
    bias = max([abs(f["median_m"]) for f in faces.values()], default=float("inf"))
    pairs = chk.match_objects(cam_objs, objects(Lb, table_z, cmask), max_d=0.05)
    cyl = chk.cylinder_axes(cam_base, Lb, table_z, cmask)
    checks = {"icp_rmse_m": (info["rmse"], info["rmse"] <= LIMITS["icp_rmse_m"]),
              "information_ratio": (inf["ratio"], inf["ratio"] >= LIMITS["information_ratio"]),
              "table_dz_m": (dz, abs(dz) <= LIMITS["table_dz_m"]),
              "table_tilt_deg": (tilt, tilt <= LIMITS["table_tilt_deg"]),
              "face_bias_m": (bias, bias <= LIMITS["face_bias_m"]),
              "objects_matched": (len(pairs), len(pairs) >= LIMITS["objects_matched"]),
              "icp_shift_m": (shift, shift <= LIMITS["icp_shift_m"]),
              "rigid": (rigid, rigid <= LIMITS["rigid"] and np.linalg.det(T[:3, :3]) > 0)}
    return {"T_base_lidar": T, "T_init": T1, "table_z": table_z,
            "camera_table_tilt_deg": float(np.degrees(np.arccos(np.clip(n_c[2], -1, 1)))),
            "lidar_table_height_m": d_l, "lidar_table_vs_gravity_deg": float(np.degrees(np.arccos(np.clip(n_l @ up, -1, 1)))),
            "layout": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in m.items()},
            "camera_objects": [{"top": o["top"].round(4).tolist(), "height": round(o["height"], 4)} for o in cam_objs],
            "lidar_objects_considered": len(lid_objs),
            "icp": {k: info[k] for k in ("fitness", "rmse", "voxel", "max_dist", "n_src")},
            "information": inf, "table": {"dz_m": dz, "tilt_deg": tilt, "n_points": n_tb}, "faces": faces,
            "passes": passes, "levelling_fix_deg": levelling_fix, "plane_rank": plane_rank, "planes_tried": len(cands),
            "objects": pairs, "cylinders": cyl,
            "checks": {k: {"value": float(v), "limit": LIMITS[k], "ok": bool(ok)} for k, (v, ok) in checks.items()},
            "ok": all(ok for _, ok in checks.values())}
