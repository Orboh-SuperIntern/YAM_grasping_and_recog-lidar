"""Keep the LiDAR calibration right while its mount creeps (LiDAR plan step P2, 2026-12-10, Sun). **Moves nothing.**

On 12-10 the LiDAR in its new fixture turned about 3 deg within 15 min of being calibrated, then crept back at about
0.1 deg/min (seen in both its point cloud and its IMU), which puts LiDAR points 2-3 cm off on the table. The room
around the table does not move, so each new scan is aligned onto the scan saved with the calibration (point-to-plane
ICP in the LiDAR's own frame, over the whole room) and the calibration is carried along:

    T_base_lidar(now) = T_base_lidar(calibration) @ T_ref_now      (T_ref_now: now's LiDAR frame -> the reference's)

The work area (where the sheet and objects change between scans) and the arm are left out of the alignment.
"""
from __future__ import annotations

import numpy as np

STAGES = (0.10, 0.04, 0.02)   # ICP max correspondence distances [m], coarse to fine
VOXEL = 0.02                  # [m]
MAX_TURN_DEG = 10.0           # a bigger change means the LiDAR was moved: recalibrate instead
MIN_FITNESS = 0.5             # share of the scan that found the reference within the last stage's distance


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


def track(ref_lidar: np.ndarray, now_lidar: np.ndarray, T_base_lidar: np.ndarray,
          area_xy: tuple[np.ndarray, np.ndarray] | None = None, table_z: float = 0.0) -> dict:
    """T_base_lidar for `now_lidar` (LiDAR frame), given the calibration's T_base_lidar and the LiDAR scan saved with
    it (`ref_lidar`). Returns {"T_base_lidar", "T_ref_now", "turn_deg", "shift_m", "fitness", "rmse_m", "n"};
    raises TrackError when the scans do not line up (moved too far, or too little of the room in common)."""
    import open3d as o3d
    reg = o3d.pipelines.registration
    ref = _pcd(static_points(ref_lidar, T_base_lidar, area_xy, table_z), VOXEL)
    now = _pcd(static_points(now_lidar, T_base_lidar, area_xy, table_z), VOXEL)
    if len(ref.points) < 500 or len(now.points) < 500:
        raise TrackError(f"too few static points ({len(ref.points)} reference, {len(now.points)} now)")
    T = np.eye(4)
    for md in STAGES:
        r = reg.registration_icp(now, ref, md, T, reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=md)))
        T = r.transformation
    turn = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))
    out = {"T_ref_now": T, "T_base_lidar": T_base_lidar @ T, "turn_deg": turn,
           "shift_m": float(np.linalg.norm(T[:3, 3])), "fitness": float(r.fitness), "rmse_m": float(r.inlier_rmse),
           "n": len(now.points)}
    if turn > MAX_TURN_DEG:
        raise TrackError(f"the LiDAR turned {turn:.1f} deg since the calibration: it was moved, recalibrate")
    if r.fitness < MIN_FITNESS:
        raise TrackError(f"only {r.fitness:.0%} of the scan lines up with the calibration's (room changed?)")
    return out
