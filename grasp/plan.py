#!/usr/bin/env python3
"""Grasp candidates (camera frame) → YAM base frame → IK. **Does not move the arm.**

Ported from the OpenArm planner (legacy_openarm/grasp/plan.py) to one 6-DOF I2RT YAM arm with its stock gripper.

1. Object point cloud (object.npy from grasp/tools/snap.py) → GraspGenX with the YAM gripper sweep box
   (grasp/config/yam_sweep.json). GraspGenX grasp frame = flange (origin), +Z approach, +X closing, which is
   exactly YAM's `gripper` (flange) frame, so a grasp pose IS the flange target (no extra transform).
2. T_base_cam (fixed camera on a stand; grasp/handeye.py) → base frame.
3. Filters (same ideas as on OpenArm): approach within --max-tilt of straight down, fingertip corners above the
   table, grasp centred on the object (or on the long axis of long objects / under the jaws for wide ones),
   jaw clearance, grasp depth, and the open jaws swept from the pregrasp not hitting the other objects.
4. In score order, take the first candidate (and its 180° flip about the approach) where above → pregrasp →
   grasp → lift all solve on one IK branch, stay in the joint ranges / keep-out boxes and keep the arm above the table.
5. Write plan.json (joint angles in degrees, 6 values) and plan.png.

    python grasp/plan.py grasp/runs/cap_xxx --q 0,0,0,0,0,0
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pinocchio as pin  # noqa: E402

from grasp import arm as armcfg  # noqa: E402
from grasp import gripper as grip  # noqa: E402
from grasp.depth import grasp_depths, jaw_clearance  # noqa: E402
from grasp.infer import infer_grasps, infer_graspnet, load_sweep, scene_cloud  # noqa: E402
from ik.yam_ik import YamIK  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])  # 180 deg about the approach axis (symmetric gripper)
# Points on the arm used for the table / keep-out checks (frames of urdf/yam/yam.urdf)
ARM_FRAMES = ["link2", "link3", "link4", "link5", "gripper", "tcp"]


def t_base_cam() -> np.ndarray:
    p = os.environ.get("GRASP_T_BASE_CAM", os.path.join(HERE, "config", "T_base_cam.json"))
    if not os.path.exists(p):
        raise SystemExit(f"[plan] no hand-eye calibration {p}: run grasp/handeye.py first (fixed camera → T_base_cam.json)")
    return np.array(json.load(open(p))["T_base_cam"])


def arm_points(ik: YamIK, q) -> np.ndarray:
    """Joint/frame origins of link2..tcp, the midpoints between them, and the 4 fingertip corners (base frame)."""
    P = ik.frame_positions(q, ARM_FRAMES)
    mids = (P[:-1] + P[1:]) / 2
    Tg = ik.data.oMf[ik.model.getFrameId("gripper")].homogeneous
    return np.vstack([P, mids, tip_corners(Tg)])


def tip_corners(Tg: np.ndarray) -> np.ndarray:
    """The 4 outer corners of the open fingertips for a flange pose Tg (4x4)."""
    tip = Tg[:3, 3] + grip.TIP * Tg[:3, 2]
    return np.array([tip + sx * grip.CORNER_X * Tg[:3, 0] + sy * grip.CORNER_Y * Tg[:3, 1] for sx in (-1, 1) for sy in (-1, 1)])


def in_keepout(P: np.ndarray, boxes) -> bool:
    for b in boxes:
        if np.any((P[:, 0] >= b[0]) & (P[:, 0] <= b[1]) & (P[:, 1] >= b[2]) & (P[:, 1] <= b[3]) & (P[:, 2] >= b[4]) & (P[:, 2] <= b[5])):
            return True
    return False


def floor_plane_base(cap_dir, T_bc):
    """Table plane from the capture's depth (RANSAC) → base frame. Returns (unit normal pointing up, d), height = n·p + d.
    Cached in <cap>/floor_plane.json. GRASP_FLOOR_Z (a flat table at that height) overrides the fit."""
    if os.environ.get("GRASP_FLOOR_Z"):
        return np.array([0.0, 0.0, 1.0]), -float(os.environ["GRASP_FLOOR_Z"])
    cf = os.path.join(cap_dir, "floor_plane.json")
    if os.path.exists(cf):
        c = json.load(open(cf))
        if np.allclose(c.get("T_base_cam", []), T_bc):
            return np.array(c["n"]), float(c["d"])
    import open3d as o3d
    from grasp.capture import depth_to_points
    K = np.array(json.load(open(os.path.join(cap_dir, "intrinsics.json")))["K"])
    dep = np.load(os.path.join(cap_dir, "depth.npy"))
    K2 = K.copy(); K2[:2] /= 2
    pts, _ = depth_to_points(np.ascontiguousarray(dep[::2, ::2]), K2, zmax=float(os.environ.get("GRASP_CAM_ZMAX", "2.0")))
    pb = pts @ T_bc[:3, :3].T + T_bc[:3, 3]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pb.astype(float))).voxel_down_sample(0.005)
    (a, b, c, d), _ = pc.segment_plane(0.008, 3, 2000)
    n = np.array([a, b, c]); nn = np.linalg.norm(n)
    n, d = n / nn, d / nn
    if n[2] < 0:
        n, d = -n, -d
    json.dump({"n": n.tolist(), "d": float(d), "T_base_cam": np.asarray(T_bc).tolist()}, open(cf, "w"))
    return n, d


def se3(T):
    return pin.SE3(T[:3, :3].copy(), T[:3, 3].copy())


def segment_clear(ik, qa, qb, n_b, d_b, min_h, boxes, n=12) -> bool:
    """Joint-linear segment qa→qb keeps every arm point ≥ min_h above the table and out of the keep-out boxes."""
    for s in np.linspace(0, 1, n):
        P = arm_points(ik, qa + (qb - qa) * s)
        if float(np.min(P @ n_b + d_b)) < min_h or (boxes and in_keepout(P, boxes)):
            return False
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cap_dir")
    ap.add_argument("--q", default=None, help="current joint angles [deg, 6 values]. Default: GRASP_REST")
    ap.add_argument("--max-tilt", type=float, default=45.0, help="allowed tilt of the approach from straight down [deg]")
    ap.add_argument("--pregrasp", type=float, default=0.08, help="pregrasp: this far back along the approach [m]")
    ap.add_argument("--above", type=float, default=0.10,
                    help="'above' waypoint: the pregrasp raised by this much [m]. The arm comes from the rest pose to here "
                         "in a joint-space move, then descends in short moves (keeps the transit away from the objects)")
    ap.add_argument("--lift", type=float, default=0.10)
    ap.add_argument("--host", default=os.environ.get("GRASP_GRASPGEN_HOST", "localhost"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("GRASP_GRASPGEN_PORT", "5556")))
    ap.add_argument("--floor-clear", type=float, default=0.006, help="min height of the lowest fingertip corner above the table [m]")
    ap.add_argument("--arm-clear", type=float, default=0.02,
                    help="min height of the arm's joints/flange above the table along every planned segment [m]")
    ap.add_argument("--center-tol", type=float, default=0.02, help="max horizontal distance from the grasp centre to the object's centre [m]")
    ap.add_argument("--max-branch-deg", type=float, default=45.0, help="max joint change between grasp and pre/lift/above [deg]")
    ap.add_argument("--obstacle-margin", type=float, default=0.010, help="clearance around the jaws for the obstacle check [m]")
    ap.add_argument("--obstacle-objects", action="store_true",
                    help="drop grasps whose open jaws (swept from the pregrasp) hit the other YOLOE objects (object_alt_*.npy from snap.py --yoloe)")
    ap.add_argument("--avoid-obstacles", action="store_true",
                    help="same check against every above-table depth point that is not the target (no segmentation needed)")
    ap.add_argument("--jaw-clear", type=float, default=None,
                    help="min gap between the open jaws' inner faces and the object on both sides [m] (e.g. 0.008)")
    ap.add_argument("--thick-tol", type=float, default=None, help="max object-centre offset along the jaw thickness (Yg) [m]")
    ap.add_argument("--min-depth", type=float, default=float(os.environ.get("GRASP_MIN_DEPTH", "0")),
                    help="min grasp depth (fingertips → where the closed jaws meet the object's widest part) [m]. 0 = off")
    ap.add_argument("--min-depth-frac", type=float, default=0.5,
                    help="lower --min-depth to (object height × this) for low objects (0 = keep --min-depth)")
    ap.add_argument("--push-depth", type=float, default=0.0, help="move every grasp this much further along its approach [m]")
    ap.add_argument("--raise-to-clear", type=float, default=0.03,
                    help="back grasps off along the approach by up to this much [m] so the fingertips clear the table (low objects)")
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--max-try", type=int, default=200, help="max number of candidates to run IK on")
    ap.add_argument("--rounds", type=int, default=1, help="number of GraspGenX calls to pool")
    ap.add_argument("--per-call", type=int, default=600, help="grasps per GraspGenX call (sweep mode)")
    ap.add_argument("--model", choices=["graspgenx", "graspnet"], default="graspgenx")
    ap.add_argument("--reinfer", action="store_true", help="re-run GraspGenX even if a cached result exists")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--prefer", default=None, help="preferred posture [deg] for choosing among IK branches (default GRASP_PREFER)")
    a = ap.parse_args(argv)

    obj = np.load(os.path.join(a.cap_dir, "object.npy"))
    T_bc = t_base_cam()
    cache = os.path.join(a.cap_dir, "grasps_cam.npz" if a.model == "graspgenx" else "grasps_graspnet.npz")
    if os.path.exists(cache) and not a.reinfer:
        z = np.load(cache); G, S = z["G"], z["S"]; print(f"[plan] reusing {cache}")
    elif a.model == "graspnet":
        scene = scene_cloud(a.cap_dir, obj)
        Gs, Ss = [], []
        for k in range(a.rounds):
            g, sc = infer_graspnet(scene, host=a.host, seed=k, max_width=grip.MAX_OPEN)
            Gs.append(g); Ss.append(sc)
        G, S = np.concatenate(Gs), np.concatenate(Ss)
        o = np.argsort(-S); G, S = G[o], S[o]
        np.savez(cache, G=G, S=S)
    else:
        Gs, Ss = [], []
        for k in range(a.rounds):  # diffusion samples differ each call, so pool several calls
            g, sc = infer_grasps(obj, sweep=load_sweep(grip.SWEEP_JSON), host=a.host, port=a.port,
                                 num_grasps=400, topk=200, seed=k, sweep_num=a.per_call)
            Gs.append(g); Ss.append(sc)
        G, S = np.concatenate(Gs), np.concatenate(Ss)
        np.savez(cache, G=G, S=S)
    if len(S) == 0:
        print("[plan] the grasp model returned no candidates"); return 1
    Gb = np.einsum("ij,njk->nik", T_bc, G)  # flange poses in the base frame
    if a.push_depth:
        Gb[:, :3, 3] += a.push_depth * Gb[:, :3, 2]
    tilt = np.degrees(np.arccos(np.clip(Gb[:, :3, 2] @ np.array([0, 0, -1.0]), -1, 1)))
    n_b, d_b = floor_plane_base(a.cap_dir, T_bc)

    def lowest_corner(Tg):
        return float(np.min(tip_corners(Tg) @ n_b + d_b))
    clear = np.array([lowest_corner(T) for T in Gb])
    if a.raise_to_clear > 0:  # low objects: back the grasp off along the approach until the tips clear the table
        cosz = np.clip(-Gb[:, 2, 2], 0.3, 1.0)
        back = np.clip((a.floor_clear - clear) / cosz, 0.0, None)
        fix = (back > 0) & (back <= a.raise_to_clear)
        Gb[fix, :3, 3] -= back[fix, None] * Gb[fix, :3, 2]
        clear = np.array([lowest_corner(T) for T in Gb])
        print(f"[plan] raised {int(fix.sum())} grasps off the table (<= {a.raise_to_clear*100:.1f} cm)")

    ob_b = obj @ T_bc[:3, :3].T + T_bc[:3, 3]
    ob_c = ob_b.mean(0)
    tcp_all = np.einsum("nij,j->ni", Gb[:, :3, :3], [0, 0, grip.TCP]) + Gb[:, :3, 3]
    cdist = np.linalg.norm(tcp_all[:, :2] - ob_c[:2], axis=1)
    # long objects: distance from the long axis instead of the centre (ends excluded); wide objects (wider than the
    # jaws open): require object points under the TCP (grasp a rim or wall)
    ob_xy = ob_b[:, :2]
    _, _, Vt = np.linalg.svd(ob_xy - ob_xy.mean(0), full_matrices=False)
    ax = Vt[0]
    L = float(np.ptp(np.percentile((ob_xy - ob_xy.mean(0)) @ ax, [2, 98])))
    W = float(np.ptp(np.percentile((ob_xy - ob_xy.mean(0)) @ Vt[1], [2, 98])))
    if W > grip.MAX_OPEN * 0.65:
        sub = ob_xy[:: max(1, len(ob_xy) // 600)]
        near = np.full(len(tcp_all), np.inf)
        for k0 in range(0, len(tcp_all), 400):
            dd = np.linalg.norm(tcp_all[k0:k0 + 400, None, :2] - sub[None, :, :2], axis=2)
            near[k0:k0 + 400] = dd.min(1)
        cdist = np.where(near <= 0.015, 0.0, np.inf)
        print(f"[plan] wide object ({L * 1000:.0f}×{W * 1000:.0f} mm): object under the TCP instead of its centre "
              f"({int(np.isfinite(cdist).sum())} grasps)")
    elif L > 2 * max(W, 1e-3):
        rel_xy = tcp_all[:, :2] - ob_xy.mean(0)
        along, perp = rel_xy @ ax, np.abs(rel_xy @ Vt[1])
        cdist = np.where(np.abs(along) <= L / 2 - 0.03, perp, np.inf)
        print(f"[plan] long object ({L * 1000:.0f}×{W * 1000:.0f} mm): distance from its long axis "
              f"({int(np.sum(cdist <= a.center_tol))} within {a.center_tol * 100:.0f} cm)")
    rel = np.einsum("nji,nj->ni", Gb[:, :3, :3], ob_c[None, :] - tcp_all)  # object centre in each grasp frame
    toff, coff = np.abs(rel[:, 1]), np.abs(rel[:, 0])
    cheap = np.flatnonzero((tilt <= a.max_tilt) & (clear >= a.floor_clear) & (cdist <= a.center_tol) & (S >= a.min_score))
    half = grip.MAX_OPEN / 2
    jclr = np.full(len(Gb), np.inf)
    if a.jaw_clear is not None:
        jclr[:] = -np.inf
        for i in cheap:
            jclr[i] = jaw_clearance((ob_b - tcp_all[i]) @ Gb[i][:3, :3], half)
        print(f"[plan] jaw clearance: {int(np.sum(jclr >= a.jaw_clear))} grasps keep ≥{a.jaw_clear*1000:.0f} mm "
              f"(inner gap {half * 2000:.0f} mm)")
    depth = np.full(len(Gb), np.inf)
    if a.min_depth > 0 and a.min_depth_frac > 0:
        h_obj = float(np.percentile(ob_b @ n_b + d_b, 98))
        if h_obj * a.min_depth_frac < a.min_depth:
            print(f"[plan] object height {h_obj * 1000:.0f} mm → min grasp depth {a.min_depth * 1000:.0f} → "
                  f"{h_obj * a.min_depth_frac * 1000:.0f} mm")
            a.min_depth = h_obj * a.min_depth_frac
    if a.min_depth > 0:
        depth = np.zeros(len(Gb))
        if len(cheap):
            depth[cheap] = grasp_depths(Gb[cheap], ob_b, half, grip.TIP)
        print(f"[plan] grasp depth: {int(np.sum(depth >= a.min_depth))} of {len(cheap)} grasps ≥{a.min_depth*1000:.0f} mm")
    hit = np.zeros(len(Gb), bool)
    obst = None
    if a.obstacle_objects:
        alts = [np.load(f) for f in sorted(glob.glob(os.path.join(a.cap_dir, "object_alt_*.npy")))]
        obst = np.vstack([p @ T_bc[:3, :3].T + T_bc[:3, 3] for p in alts]) if alts else np.zeros((0, 3))
    elif a.avoid_obstacles:
        from scipy.spatial import cKDTree
        from grasp.capture import depth_to_points
        Kc = np.array(json.load(open(os.path.join(a.cap_dir, "intrinsics.json")))["K"])
        sp, _ = depth_to_points(np.load(os.path.join(a.cap_dir, "depth.npy")), Kc, zmax=2.0)
        sb = sp @ T_bc[:3, :3].T + T_bc[:3, 3]
        hgt = sb @ n_b + d_b
        sb = sb[(hgt > 0.008) & (hgt < 0.30)]
        dist, _ = cKDTree(ob_b).query(sb, k=1)
        obst = sb[dist > 0.012]
    if obst is not None and len(obst):
        obst = obst[np.linalg.norm(obst[:, :2] - ob_c[:2], axis=1) < 0.30]
        fx, fy, mg = grip.FINGER_WIDTH, grip.FINGER_HALF_THICK, a.obstacle_margin
        for i in cheap:  # open jaws (pads + fingertips) swept from the pregrasp to the grasp
            q = (obst - Gb[i][:3, 3]) @ Gb[i][:3, :3]
            inx = (np.abs(q[:, 0]) >= half - mg) & (np.abs(q[:, 0]) <= half + fx + mg)
            iny = np.abs(q[:, 1]) <= fy + mg
            inz = (q[:, 2] >= grip.TIP - grip.FACE_LEN - a.pregrasp - mg) & (q[:, 2] <= grip.TIP + mg)
            hit[i] = np.sum(inx & iny & inz) > 8
        print(f"[plan] obstacles: {len(obst)} points near the target; {int(hit[cheap].sum())} of {len(cheap)} grasps would hit them")
    print(f"[plan] filters: tilt ok {int(np.sum(tilt <= a.max_tilt))}, table ok {int(np.sum(clear >= a.floor_clear))}, "
          f"centre ok {int(np.sum(cdist <= a.center_tol))}, score ok {int(np.sum(S >= a.min_score))}")
    order = [i for i in np.argsort(-S) if tilt[i] <= a.max_tilt and clear[i] >= a.floor_clear and cdist[i] <= a.center_tol
             and not hit[i]
             and (a.thick_tol is None or (toff[i] <= a.thick_tol and coff[i] <= a.center_tol))
             and (a.jaw_clear is None or jclr[i] >= a.jaw_clear)
             and depth[i] >= a.min_depth and S[i] >= a.min_score]
    print(f"[plan] {len(S)} candidates, {len(order)} pass the filters (approach ≤{a.max_tilt:.0f}° from vertical)")

    ik = YamIK()
    q0 = np.deg2rad(armcfg.parse_q(a.q) or armcfg.rest_deg())
    q_pref = np.deg2rad(armcfg.parse_q(a.prefer) or armcfg.prefer_deg())
    rng = np.random.default_rng(0)
    seeds = [q_pref] + [np.deg2rad(s) for s in armcfg.ik_seeds_deg()] + [q0, (ik.lo + ik.hi) / 2] + \
            [ik.random_q(rng) for _ in range(5)]
    box_lo, box_hi = armcfg.ik_box_rad()
    boxes = armcfg.keepout_boxes()

    def solve(T, first_seed, ref):
        """Best IK solution for the flange pose T (closest to `ref`), or None."""
        best = None
        for sd in [first_seed] + seeds:
            q, ok, _, _ = ik.solve(se3(T), sd, max_iter=200)
            if ok and ik.within_limits(q) and np.all(q >= box_lo) and np.all(q <= box_hi):
                d = np.max(np.abs(q - ref))
                if best is None or d < best[0]:
                    best = (d, q)
                if first_seed is not q_pref and d < np.radians(5):
                    break  # seeded from a neighbour pose and landed on the same branch: good enough
        return None if best is None else best[1]

    result = None
    why = {}
    for rank, i in enumerate(order[:a.max_try]):
        for flip in (False, True):
            Tg = Gb[i] @ (FLIP if flip else np.eye(4))
            Tpre = Tg.copy(); Tpre[:3, 3] -= a.pregrasp * Tg[:3, 2]
            Tabove = Tpre.copy(); Tabove[2, 3] += a.above
            Tlift = Tg.copy(); Tlift[2, 3] += a.lift
            qg = solve(Tg, q_pref, q_pref)
            if qg is None:
                why["ik_grasp"] = why.get("ik_grasp", 0) + 1; continue
            qs = [solve(T, qg, qg) for T in (Tpre, Tabove, Tlift)]
            if any(q is None for q in qs):
                why["ik_pre_above_lift"] = why.get("ik_pre_above_lift", 0) + 1; continue
            qp, qa_, ql = qs
            if max(np.max(np.abs(np.rad2deg(q - qg))) for q in qs) > a.max_branch_deg:
                why["branch"] = why.get("branch", 0) + 1; continue
            # the arm (not only the fingertips) stays above the table and out of the keep-out boxes along
            # rest → above → pre → grasp → lift (the fingertips may go down to --floor-clear at the grasp)
            if not segment_clear(ik, q0, qa_, n_b, d_b, a.arm_clear, boxes):
                why["transit_low"] = why.get("transit_low", 0) + 1; continue
            if not all(segment_clear(ik, x, y, n_b, d_b, a.floor_clear, boxes) for x, y in ((qa_, qp), (qp, qg), (qg, ql))):
                why["near_low"] = why.get("near_low", 0) + 1; continue
            result = dict(rank=int(rank), idx=int(i), score=float(S[i]), tilt_deg=float(tilt[i]), flip=flip, arm="yam",
                          T_grasp_base=Tg.tolist(), q_start_deg=np.rad2deg(q0).tolist(),
                          q_above_deg=np.rad2deg(qa_).tolist(), q_pre_deg=np.rad2deg(qp).tolist(),
                          q_grasp_deg=np.rad2deg(qg).tolist(), q_lift_deg=np.rad2deg(ql).tolist(),
                          depth_m=None if not np.isfinite(depth[i]) else float(depth[i]))
            break
        if result:
            break
    if not result:
        print(f"[plan] no candidate where above, pregrasp, grasp and lift all solve and clear the table: {why}")
        return 1
    tcp = (np.array(result["T_grasp_base"]) @ np.r_[0, 0, grip.TCP, 1])[:3]
    d = float(np.min(np.linalg.norm(ob_b - tcp, axis=1)))
    result["tcp_base"] = tcp.tolist(); result["tcp_to_object_m"] = d
    result["floor"] = {"n": n_b.tolist(), "d": float(d_b)}
    pj = os.path.join(a.cap_dir, "pick.json")  # carry the material (snap.py --yoloe) into plan.json
    if os.path.exists(pj):
        c = json.load(open(pj)).get("chosen", {})
        result["material"] = c.get("material"); result["mat_conf"] = c.get("mat_conf")
    json.dump(result, open(os.path.join(a.cap_dir, "plan.json"), "w"), indent=2)
    print(f"[plan] chosen: rank {result['rank']} score {result['score']:.2f} tilt {result['tilt_deg']:.0f}° flip={result['flip']}"
          + (f" depth {result['depth_m']*1000:.0f} mm" if result.get('depth_m') is not None else "") + (f" (skipped: {why})" if why else ""))
    for k in ("q_start_deg", "q_above_deg", "q_pre_deg", "q_grasp_deg", "q_lift_deg"):
        print(f"  {k:12s} " + " ".join(f"{v:+7.1f}" for v in result[k]))
    print(f"  TCP {np.round(tcp, 3).tolist()}  distance to nearest object point {d*1000:.0f} mm")
    if not a.no_render:
        render(a.cap_dir, result, ob_b, ik)
    return 0


def render(cap_dir, r, ob, ik):
    """Stick figure of the arm at the start and grasp poses, the object and the grasp axes → plan.png."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frames = ["base", "link1", "link2", "link3", "link4", "link5", "gripper", "tcp"]
    fig = plt.figure(figsize=(13, 6))
    for col, (title, key, c) in enumerate([("start pose", "q_start_deg", "gray"), ("grasp pose (IK)", "q_grasp_deg", "tab:blue")]):
        axp = fig.add_subplot(1, 2, col + 1, projection="3d")
        P = ik.frame_positions(np.deg2rad(r[key]), frames)
        axp.plot(*P.T, "-o", c=c, lw=3, ms=4)
        axp.scatter(*ob[::3].T, s=2, c="red", label="object")
        Tg = np.array(r["T_grasp_base"]); o = Tg[:3, 3]
        for k, cc in zip(range(3), ["r", "g", "b"]):
            axp.plot(*np.c_[o, o + 0.08 * Tg[:3, k]], c=cc, lw=2)
        axp.scatter(*np.array(r["tcp_base"]), s=60, c="lime", marker="*", label="target TCP")
        axp.set_title(title); axp.set_xlabel("x fwd"); axp.set_ylabel("y left"); axp.set_zlabel("z up")
        allp = np.vstack([P, ob]); m = allp.mean(0); rr = np.ptp(allp, 0).max() / 2 + 0.02
        axp.set_xlim(m[0] - rr, m[0] + rr); axp.set_ylim(m[1] - rr, m[1] + rr); axp.set_zlim(m[2] - rr, m[2] + rr)
        axp.view_init(elev=20, azim=-60); axp.legend(loc="upper left", fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(cap_dir, "plan.png"), dpi=85)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
