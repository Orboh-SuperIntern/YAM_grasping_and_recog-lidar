"""Where the LiDAR is, from the arm it sees: fit the LiDAR's points on the arm to the arm's URDF meshes placed by FK
(grasp/arm_model.py), over several arm poses at once, plus the table plane the arm touched. **Moves nothing.**

Why: the room alignment (grasp/lidar_pose.py) follows small bumps of the LiDAR's box, but it can only be as good as
the calibration it started from, and its camera cross-check needs bare table (12-18: the tarp covered it, and every
round ran camera only). The arm is known exactly in the base frame, so it is the best reference there is.

    from grasp import lidar_armcal as lac
    fit = lac.fit(scans, models, T_base_lidar, table=(n, d))
    fit.ok, fit.T_base_lidar, fit.lines()

scans:  per pose, the LiDAR points in the LiDAR frame (N, 3).
models: per pose, (P, N) = arm surface points and outward normals in the base frame (ArmModel.points(q)[:2]).

Method: start from the current T_base_lidar; take the LiDAR points within GATES[0] of the arm model (and more than
TABLE_CLEAR above the table, so the table under the arm doesn't count); solve a small rigid correction by
point-to-plane least squares (Huber), jointly over all poses; tighten the gate and repeat. The table plane adds
point-to-plane rows from the LiDAR's table points (roll, pitch, height), the arm fixes the rest (yaw, x, y).
The correction is applied in the base frame: T_new = dT @ T_base_lidar.

Accepted (fit.ok) only if: rmse <= MAX_RMSE, at least MIN_POINTS arm points on at least MIN_POSES poses, the
correction <= MAX_SHIFT / MAX_TURN (bigger means the start was wrong, not a bump: recalibrate from scratch with
grasp/tools/lidar_calib.py), and every direction is constrained (the information matrix's smallest/largest
eigenvalue ratio >= MIN_INFO).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GATES = (0.05, 0.03, 0.02, 0.012)   # correspondence gates [m], one round of iterations each
ITERS = 8                           # Gauss-Newton steps per gate
HUBER = 0.006                       # [m]
TABLE_CLEAR = 0.012                 # arm points must be this far above the table plane [m]
TABLE_BAND = 0.015                  # LiDAR table points: within this of the plane, outside the arm [m]
TABLE_WEIGHT = 0.5                  # table rows count this much relative to arm rows (after balancing by count)
MAX_RMSE = 0.006
MIN_POINTS = 300
MIN_POSES = 4
MAX_SHIFT = 0.03
MAX_TURN_DEG = 5.0
MIN_INFO = 1e-3


def _skew_rows(p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Jacobian rows of n . (p + w x p + t) wrt (w, t): [p x n, n]."""
    return np.hstack([np.cross(p, n), n])


def _exp(w: np.ndarray, t: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    R = np.eye(3) if th < 1e-12 else np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T


def turn_deg(T: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))


@dataclass
class ArmFit:
    T_base_lidar: np.ndarray
    dT: np.ndarray
    rmse: float
    n_points: int
    n_poses: int
    per_pose: list
    info_ratio: float
    table_rows: int
    table_offset_mm: float
    reasons: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.reasons

    @property
    def shift_m(self) -> float:
        return float(np.linalg.norm(self.dT[:3, 3]))

    @property
    def turn(self) -> float:
        return turn_deg(self.dT)

    def lines(self) -> list[str]:
        head = (f"LiDAR from the arm: {'OK' if self.ok else 'REFUSED'}: correction {self.turn:.2f} deg, "
                f"{self.shift_m * 1000:.1f} mm; rmse {self.rmse * 1000:.1f} mm over {self.n_points} arm points on "
                f"{self.n_poses} poses; table {self.table_offset_mm:+.1f} mm ({self.table_rows} pts); "
                f"weakest direction {self.info_ratio:.3f}")
        return [head] + [f"  refused: {r}" for r in self.reasons]

    def as_dict(self) -> dict:
        return {"ok": self.ok, "T_base_lidar": self.T_base_lidar.tolist(), "dT": self.dT.tolist(),
                "turn_deg": self.turn, "shift_m": self.shift_m, "rmse_m": self.rmse, "n_points": self.n_points,
                "n_poses": self.n_poses, "per_pose": self.per_pose, "info_ratio": self.info_ratio,
                "table_rows": self.table_rows, "table_offset_mm": self.table_offset_mm, "reasons": self.reasons}


def _near(B: np.ndarray, P: np.ndarray, gate: float):
    from scipy.spatial import cKDTree
    d, i = cKDTree(P).query(B, distance_upper_bound=gate)
    sel = np.isfinite(d)
    return sel, i


def fit(scans, models, T_base_lidar, table=None, gates=GATES, iters=ITERS) -> ArmFit:
    """One rigid correction of T_base_lidar that puts the LiDAR's arm points on the arm model in every pose.
    table = (n, d) of the table plane in the base frame (height = n.p + d), or None."""
    T0 = np.asarray(T_base_lidar, float)
    scans = [np.asarray(s, float)[np.isfinite(s).all(1)] for s in scans]
    if table is not None:
        tn, td = np.asarray(table[0], float), float(table[1])
    dT = np.eye(4)
    used = [np.zeros(0, int) for _ in scans]
    for gate in gates:
        for _ in range(iters):
            T = dT @ T0
            rows, res, wts = [], [], []
            n_arm = 0
            for k, (L, (P, N)) in enumerate(zip(scans, models)):
                B = L @ T[:3, :3].T + T[:3, 3]
                lo, hi = P.min(0) - gate, P.max(0) + gate
                box = np.where((B > lo).all(1) & (B < hi).all(1))[0]
                if table is not None:
                    box = box[B[box] @ tn + td > TABLE_CLEAR]
                sel, idx = _near(B[box], P, gate)
                j = box[sel]; m = idx[sel]
                used[k] = j
                if len(j):
                    rows.append(_skew_rows(B[j], N[m]))
                    res.append(np.einsum("ij,ij->i", B[j] - P[m], N[m]))
                    wts.append(np.ones(len(j)))
                    n_arm += len(j)
            if table is not None and n_arm:
                tb = []
                for L, (P, _) in zip(scans, models):
                    B = L @ T[:3, :3].T + T[:3, 3]
                    h = B @ tn + td
                    far = np.linalg.norm(B[:, :2] - P[:, :2].mean(0), axis=1) > 0.35
                    tb.append(B[(np.abs(h) < TABLE_BAND) & far])
                tb = np.vstack(tb) if tb else np.zeros((0, 3))
                if len(tb) > 4000:
                    tb = tb[np.random.default_rng(0).choice(len(tb), 4000, replace=False)]
                if len(tb):
                    rows.append(_skew_rows(tb, np.repeat(tn[None], len(tb), 0)))
                    res.append(tb @ tn + td)
                    wts.append(np.full(len(tb), TABLE_WEIGHT * n_arm / len(tb)))
            if not rows:
                break
            J, r, w = np.vstack(rows), np.concatenate(res), np.concatenate(wts)
            a = np.abs(r)
            w = w * np.where(a <= HUBER, 1.0, HUBER / np.maximum(a, 1e-12))
            H = J.T @ (J * w[:, None])
            g = J.T @ (w * r)
            try:
                x = -np.linalg.solve(H + 1e-9 * np.eye(6), g)
            except np.linalg.LinAlgError:
                break
            dT = _exp(x[:3], x[3:]) @ dT
            if np.linalg.norm(x) < 1e-6:
                break

    # final statistics at the last gate
    T = dT @ T0
    per, all_r, H = [], [], np.zeros((6, 6))
    for k, (L, (P, N)) in enumerate(zip(scans, models)):
        B = L @ T[:3, :3].T + T[:3, 3]
        box = np.where((B > P.min(0) - gates[-1]).all(1) & (B < P.max(0) + gates[-1]).all(1))[0]
        if table is not None:
            box = box[B[box] @ tn + td > TABLE_CLEAR]
        sel, idx = _near(B[box], P, gates[-1])
        j, m = box[sel], idx[sel]
        r = np.einsum("ij,ij->i", B[j] - P[m], N[m]) if len(j) else np.zeros(0)
        per.append({"points": int(len(j)), "rmse_mm": float(np.sqrt(np.mean(r ** 2)) * 1000) if len(r) else None})
        all_r.append(r)
        if len(j):
            Jk = _skew_rows(B[j], N[m]); H += Jk.T @ Jk
    r = np.concatenate(all_r) if all_r else np.zeros(0)
    # rotations and translations have different units: judge on the matrix scaled to unit diagonal
    dgn = np.sqrt(np.maximum(np.diag(H), 1e-12))
    evs = np.linalg.eigvalsh(H / np.outer(dgn, dgn)) if len(r) else np.zeros(6)
    info = float(evs[0] / evs[-1]) if len(r) and evs[-1] > 0 else 0.0
    toff, trows = float("nan"), 0
    if table is not None:
        hs = []
        for L, (P, _) in zip(scans, models):
            B = L @ T[:3, :3].T + T[:3, 3]
            h = B @ tn + td
            far = np.linalg.norm(B[:, :2] - P[:, :2].mean(0), axis=1) > 0.35
            hs.append(h[(np.abs(h) < TABLE_BAND) & far])
        hs = np.concatenate(hs) if hs else np.zeros(0)
        trows = int(len(hs)); toff = float(np.median(hs) * 1000) if len(hs) else float("nan")
    out = ArmFit(T_base_lidar=T, dT=dT, rmse=float(np.sqrt(np.mean(r ** 2))) if len(r) else float("inf"),
                 n_points=int(len(r)), n_poses=int(sum(p["points"] >= 50 for p in per)), per_pose=per,
                 info_ratio=info, table_rows=trows, table_offset_mm=toff)
    if out.n_points < MIN_POINTS:
        out.reasons.append(f"only {out.n_points} LiDAR points on the arm (need {MIN_POINTS})")
    if out.n_poses < min(MIN_POSES, len(scans)):
        out.reasons.append(f"the arm seen in {out.n_poses} poses (need {min(MIN_POSES, len(scans))})")
    if out.rmse > MAX_RMSE:
        out.reasons.append(f"rmse {out.rmse * 1000:.1f} mm > {MAX_RMSE * 1000:.0f} mm")
    if out.shift_m > MAX_SHIFT or out.turn > MAX_TURN_DEG:
        out.reasons.append(f"correction {out.turn:.1f} deg / {out.shift_m * 1000:.0f} mm is more than a bump "
                           f"({MAX_TURN_DEG:.0f} deg / {MAX_SHIFT * 1000:.0f} mm): recalibrate with lidar_calib.py")
    if info < MIN_INFO:
        out.reasons.append(f"a direction is not constrained by the arm poses (ratio {info:.1e})")
    return out


# ---- levelling on the table (what the pre-run check installs) -----------------------------------------------
# 12-18: with 20 well-spread poses the arm fit agreed on the tilt and the height, but its heading / sideways shift
# moved the LiDAR 10 cm (impossible: its box is taped) for a residual only 0.5 mm better than the right pose: seen
# from 0.8 m the links are smooth tubes, so turning and sliding along them look alike. The table plane the arm
# touched (grasp/contact.py load_table, 4 touches, rms 0.05 mm) fixes the tilt and the height exactly; the heading
# and x / y come from the calibration (the camera link) and the room alignment (grasp/lidar_pose.py).
LEVEL_OK_DEG, LEVEL_OK_MM = 0.5, 3.0        # within this: level, nothing to do (12-18: run to run the table fit reads 0.25-0.31 deg)
LEVEL_MAX_DEG, LEVEL_MAX_MM = 2.5, 30.0     # up to this: re-level (installed); more: recalibrate (lidar_calib.py)


def _rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation taking unit vector a onto unit vector b."""
    v = np.cross(a, b); s = np.linalg.norm(v); c = float(a @ b)
    if s < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / s
    ang = np.arctan2(s, c)
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def level_to_table(L: np.ndarray, T_base_lidar: np.ndarray, table, avoid: np.ndarray | None = None,
                   region: np.ndarray | None = None, reach: float = 1.0) -> tuple[np.ndarray, dict]:
    """Tilt and height of the LiDAR from the table: the LiDAR's table points (inside `region` = the frame polygon,
    base x,y, where the touched plane was measured: 12-18, the station is two desks that are not flush, and the
    whole table read 1.2 deg off; else within `reach` of the base), not within 8 cm of `avoid` = the arm) fitted with a plane (bands 3, then 1.5, then 1 cm around the current estimate),
    rotated onto the touched plane and shifted onto it. Heading and x / y are kept. Returns (T, info) with the tilt
    and the height offset found BEFORE levelling."""
    n, d = np.asarray(table[0], float), float(table[1])
    T = np.asarray(T_base_lidar, float).copy()
    L = np.asarray(L, float)[np.isfinite(L).all(1)]
    B0 = L @ T[:3, :3].T + T[:3, 3]
    if region is not None:
        from grasp.tools.station_calib import in_polygon
        keep = in_polygon(B0[:, :2], np.asarray(region, float))
    else:
        keep = np.linalg.norm(B0[:, :2], axis=1) < reach
    if avoid is not None and len(avoid):
        from scipy.spatial import cKDTree
        da, _ = cKDTree(avoid).query(B0, distance_upper_bound=0.08)
        keep &= ~np.isfinite(da)
    L = L[keep]
    info = {}
    for band in (0.03, 0.015, 0.01, 0.01):
        B = L @ T[:3, :3].T + T[:3, 3]
        h = B @ n + d
        P = B[np.abs(h - np.median(h[np.abs(h) < 0.05])) < band] if np.any(np.abs(h) < 0.05) else B[:0]
        if len(P) < 500:
            info.update(ok=False, why=f"only {len(P)} table points seen")
            return np.asarray(T_base_lidar, float), info
        c = P.mean(0)
        m = np.linalg.svd(P - c, full_matrices=False)[2][2]
        m = m * np.sign(m @ n)
        if not info:
            info.update(tilt_deg=float(np.degrees(np.arccos(np.clip(m @ n, -1, 1)))),
                        offset_mm=float(np.median(P @ n + d) * 1000))
        R = _rot_between(m, n)
        dT = np.eye(4); dT[:3, :3] = R; dT[:3, 3] = c - R @ c
        T = dT @ T
        B = L @ T[:3, :3].T + T[:3, 3]
        h = B @ n + d
        T[:3, 3] -= float(np.median(h[np.abs(h) < band])) * n
    info.update(ok=True, n=int(len(P)))
    return T, info
