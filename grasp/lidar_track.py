"""Keep the LiDAR calibration right while its mount creeps (LiDAR plan step P2, 2026-12-10, Sun). **Moves nothing.**

On 12-10 the LiDAR in its new fixture turned about 3 deg within 15 min of being calibrated, then crept back at about
0.1 deg/min (seen in both its point cloud and its IMU), which puts LiDAR points 2-3 cm off on the table. The room
around the table does not move, so each new scan is aligned onto the scan saved with the calibration (point-to-plane
ICP in the LiDAR's own frame, over the whole room) and the calibration is carried along:

    T_base_lidar(now) = T_base_lidar(calibration) @ T_ref_now      (T_ref_now: now's LiDAR frame -> the reference's)

The work area (where the sheet and objects change between scans) and the arm are left out of the alignment.

When both scans have the IMU's gravity, the alignment's tilt is checked against it: the IMU's "up" in now's frame,
turned by T_ref_now, should be the reference's "up" (12-10: 0.13-0.17 deg on good scans). A scan whose room changed a
lot (12-10 scene 3: a tarp hanging off the table, objects moved; only 49% of the scan lined up) is still accepted down
to MIN_FITNESS_IMU when the IMU agrees, and any alignment the IMU contradicts by more than MAX_IMU_DEG is refused.

Bumps (Sun, 12-10: the box may be knocked by a few mm and 1-3 deg; corrected automatically up to about 10 deg): with
both gravities the alignment starts from the IMU's tilt change (gravity_rotation), so only the heading and the shift
are left to ICP. If that start does not line up, a few other headings are tried (YAW_SEEDS_DEG about the IMU's up);
an alignment found from a shifted heading must line up at least MIN_FITNESS of the scan, IMU or not.
"""
from __future__ import annotations

import numpy as np

STAGES = (0.10, 0.04, 0.02)   # ICP max correspondence distances [m], coarse to fine
VOXEL = 0.02                  # [m]
MAX_TURN_DEG = 10.0           # a bigger change means the LiDAR was moved: recalibrate instead
MIN_FITNESS = 0.5             # share of the scan that found the reference within the last stage's distance
MIN_FITNESS_IMU = 0.35        # ... when the IMU confirms the alignment's tilt
MAX_IMU_DEG = 0.6             # the alignment's tilt vs the IMU's (12-10: 0.13-0.17 deg on good scans, 0.37 on scene 3)
YAW_SEEDS_DEG = (4.0, -4.0, 8.0, -8.0)   # other starting headings, tried only when the first start fails


class TrackError(RuntimeError):
    pass


def _pcd(p: np.ndarray, voxel: float):
    import open3d as o3d
    q = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(p, np.float64))).voxel_down_sample(voxel)
    q.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=30))
    return q


def static_points(p_lidar: np.ndarray, T_base_lidar: np.ndarray, area_xy: tuple[np.ndarray, np.ndarray] | None,
                  table_z: float = 0.0, arm_radius: float = 0.35, min_r: float = 0.25, max_r: float = 3.0,
                  above: float = 0.6) -> np.ndarray:
    """LiDAR points (LiDAR frame) of the parts of the room that should not change: within min_r..max_r of the LiDAR,
    not over the work area (base x/y box (lo, hi), up to `above` over the table) and not near the arm."""
    r = np.linalg.norm(p_lidar, axis=1)
    keep = (r > min_r) & (r < max_r)
    pb = p_lidar @ T_base_lidar[:3, :3].T + T_base_lidar[:3, 3]
    keep &= ~((np.hypot(pb[:, 0], pb[:, 1]) < arm_radius) & (pb[:, 2] < table_z + above))
    if area_xy is not None:
        lo, hi = area_xy
        keep &= ~((pb[:, 0] > lo[0]) & (pb[:, 0] < hi[0]) & (pb[:, 1] > lo[1]) & (pb[:, 1] < hi[1])
                  & (pb[:, 2] < table_z + above))
    return p_lidar[keep]


def imu_tilt_error(T_ref_now: np.ndarray, ref_gravity, now_gravity) -> float | None:
    """Angle [deg] between the IMU's up in the reference frame and now's up carried there by T_ref_now (0 = the
    alignment's tilt matches the IMU). None when either scan has no gravity (no IMU, or NaN)."""
    if ref_gravity is None or now_gravity is None:
        return None
    g0, g1 = np.asarray(ref_gravity, float), np.asarray(now_gravity, float)
    if not (np.isfinite(g0).all() and np.isfinite(g1).all()) or min(np.linalg.norm(g0), np.linalg.norm(g1)) < 1e-6:
        return None
    a = T_ref_now[:3, :3] @ (g1 / np.linalg.norm(g1))
    return float(np.degrees(np.arccos(np.clip(a @ (g0 / np.linalg.norm(g0)), -1, 1))))


def _unit(g) -> np.ndarray | None:
    g = None if g is None else np.asarray(g, float)
    if g is None or not np.isfinite(g).all() or np.linalg.norm(g) < 1e-6:
        return None
    return g / np.linalg.norm(g)


def gravity_rotation(ref_gravity, now_gravity) -> np.ndarray | None:
    """The smallest rotation R with R @ now_up = ref_up (the tilt change the IMU saw), or None without both."""
    a, b = _unit(now_gravity), _unit(ref_gravity)
    if a is None or b is None:
        return None
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else None
    V = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + V + V @ V / (1 + c)


def turn_about(axis: np.ndarray, deg: float) -> np.ndarray:
    """4x4 rotation by deg about the unit axis through the origin (Rodrigues)."""
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = np.radians(deg)
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
    return T


def track(ref_lidar: np.ndarray, now_lidar: np.ndarray, T_base_lidar: np.ndarray,
          area_xy: tuple[np.ndarray, np.ndarray] | None = None, table_z: float = 0.0,
          ref_gravity=None, now_gravity=None) -> dict:
    """T_base_lidar for `now_lidar` (LiDAR frame), given the calibration's T_base_lidar and the LiDAR scan saved with
    it (`ref_lidar`), optionally with both scans' IMU gravity (LiDAR frame). Returns {"T_base_lidar", "T_ref_now",
    "turn_deg", "shift_m", "fitness", "rmse_m", "n", "imu_err_deg" (None without IMU), "seed_deg" (the starting
    heading that lined up)}; raises TrackError when the scans do not line up (moved too far, too little of the room in
    common, or the IMU disagrees)."""
    import open3d as o3d
    reg = o3d.pipelines.registration
    ref = _pcd(static_points(ref_lidar, T_base_lidar, area_xy, table_z), VOXEL)
    now = _pcd(static_points(now_lidar, T_base_lidar, area_xy, table_z), VOXEL)
    if len(ref.points) < 500 or len(now.points) < 500:
        raise TrackError(f"too few static points ({len(ref.points)} reference, {len(now.points)} now)")
    start = np.eye(4)
    R0 = gravity_rotation(ref_gravity, now_gravity)
    if R0 is not None:
        start[:3, :3] = R0
    up = _unit(ref_gravity)
    up = np.array([0, 0, 1.0]) if up is None else up
    first, tried = None, []
    for seed in (0.0, *YAW_SEEDS_DEG):
        tried.append(seed)
        T = turn_about(up, seed) @ start
        for md in STAGES:
            r = reg.registration_icp(now, ref, md, T, reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=md)))
            T = r.transformation
        turn = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))
        out = {"T_ref_now": T, "T_base_lidar": T_base_lidar @ T, "turn_deg": turn,
               "shift_m": float(np.linalg.norm(T[:3, 3])), "fitness": float(r.fitness), "rmse_m": float(r.inlier_rmse),
               "n": len(now.points), "imu_err_deg": imu_tilt_error(T, ref_gravity, now_gravity), "seed_deg": seed}
        why = _refusal(out, shifted=seed != 0.0)
        if why is None:
            return out
        first = first or why
        if turn > MAX_TURN_DEG and seed == 0.0 and r.fitness >= MIN_FITNESS:
            break           # it lined up well, but far away: the LiDAR was moved, no other heading will do better
    raise TrackError(first + (f" (also tried starting headings {tried[1:]} deg)" if len(tried) > 1 else ""))


def _refusal(out: dict, shifted: bool) -> str | None:
    """Why an alignment is refused, or None when it is accepted (module docstring)."""
    imu, fit, turn = out["imu_err_deg"], out["fitness"], out["turn_deg"]
    if turn > MAX_TURN_DEG:
        return f"the LiDAR turned {turn:.1f} deg since the calibration: it was moved, recalibrate"
    if imu is not None and imu > MAX_IMU_DEG:
        return f"the alignment's tilt is {imu:.2f} deg off the IMU's (fitness {fit:.0%}): wrong match"
    floor = MIN_FITNESS if (imu is None or shifted) else MIN_FITNESS_IMU
    if fit < floor:
        return (f"only {fit:.0%} of the scan lines up with the calibration's (room changed?"
                + (")" if imu is None else f" the IMU agrees within {imu:.2f} deg, but under {floor:.0%})"))
    return None
