"""Merged camera + LiDAR view of the table (LiDAR plan step P2, 2026-12-10, Sun). **Moves nothing.**

Takes a LiDAR snapshot and a stand-camera frame (or reads a folder holding lidar.npz + the camera files, such as a
lidar_calib capture, and leaves it unchanged), puts both into the arm's base frame with grasp/config/T_base_cam.json
and T_base_lidar.json, and saves into the output folder (--out, default grasp/runs/lidarview_YYYYmmdd_HHMMSS/; a new
capture is saved there too):
  overlay.png   the camera image with the LiDAR points. Left: coloured by height above the table. Right: coloured by
                (LiDAR depth - camera depth) as in lidar_calib (green within 1 cm, yellow 2 cm, red worse, blue where
                the camera has no depth)
  topdown.png   seen from above over the white tape frame (the stand camera looks up the picture): camera height,
                LiDAR height, merged height, where the two differ, LiDAR intensity, and the numbers
  fused.npz     the grids (grasp/lidar_fuse.py) and the transforms; summary.json the numbers
The grids leave out LiDAR points within --lidar-min-dist of the LiDAR (it reads 1-2 cm high there); the overlay.png
pictures show all points. The LiDAR's pose for each capture comes from grasp/lidar_pose.py (room alignment with the
calibration's scan or the last good one, checked by the IMU and the camera): when none passes, the LiDAR is left out
of the grids ("LiDAR NOT USED" in the numbers, lidar_ok False) and it needs recalibrating. A new capture whose pose
passed every check becomes the next last-good scan.

    set -a && . grasp/config/sites/yam-lab.env && set +a
    PYTHONPATH=. $PY grasp/tools/lidar_overlay.py               # new capture → grasp/runs/lidarview_YYYYmmdd_HHMMSS/
    PYTHONPATH=. $PY grasp/tools/lidar_overlay.py --cap DIR     # an earlier capture (DIR is only read)
  --frames 1 (default) = the sheet loop's camera (one filtered frame, no hole filling); --frames 30 = the median of
  30 frames (lidar_calib's camera). --sheet also runs the sheet segmenter (GRASP_SHEET_SEG) for numbers on the sheet.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)

SCALE = 5            # picture pixels per grid cell
BG = (40, 40, 40)    # no data
# "where they differ" colours (BGR)
DIFF_COLOURS = [("camera only", (130, 130, 130)), ("both agree (2 cm)", (0, 170, 0)),
                ("LiDAR fills a camera hole", (170, 90, 0)), ("... and it is raised > 1 cm", (255, 255, 0)),
                ("LiDAR top > 2 cm higher", (0, 0, 255)), ("LiDAR sees > 3 cm under the top", (0, 220, 255)),
                ("hollow: LiDAR sees the table under it", (255, 0, 255))]


def heat(g: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Turbo-coloured picture of a float grid; NaN cells dark grey."""
    import cv2
    ok = np.isfinite(g)
    u8 = np.zeros(g.shape, np.uint8)
    u8[ok] = np.clip(255 * (g[ok] - lo) / max(hi - lo, 1e-9), 0, 255).astype(np.uint8)
    im = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    im[~ok] = BG
    return im


def diff_picture(cam, lid, f: dict) -> np.ndarray:
    """Categorical picture: which sensor has data where, and where they disagree (DIFF_COLOURS)."""
    from grasp import lidar_fuse as lf
    im = np.zeros(cam.n.shape + (3,), np.uint8)
    im[:] = BG
    col = dict(DIFF_COLOURS)
    with np.errstate(invalid="ignore"):
        raised_fill = (f["source"] == lf.LIDAR_FILL) & (f["fused"] > lf.RAISED)
    for m, c in (((cam.n > 0) & (lid.n == 0), col["camera only"]), (f["both"], col["both agree (2 cm)"]),
                 (f["source"] == lf.LIDAR_FILL, col["LiDAR fills a camera hole"]),
                 (raised_fill, col["... and it is raised > 1 cm"]),
                 (f["under"], col["LiDAR sees > 3 cm under the top"]), (f["higher"], col["LiDAR top > 2 cm higher"]),
                 (f["hollow"], col["hollow: LiDAR sees the table under it"])):
        im[m] = c
    return im


def panel(im: np.ndarray, area: np.ndarray, k: int, title: str) -> np.ndarray:
    """Grid picture → shown from above (lidar_fuse.to_display), outside the area dimmed, scaled, outlined, titled."""
    import cv2
    from grasp.lidar_fuse import to_display
    im = im.copy()
    im[~area] = (im[~area] * 0.35).astype(np.uint8)
    im = np.ascontiguousarray(np.stack([to_display(im[..., c], k) for c in range(3)], -1))
    a = to_display(area, k).astype(np.uint8)
    im = cv2.resize(im, (im.shape[1] * SCALE, im.shape[0] * SCALE), interpolation=cv2.INTER_NEAREST)
    a = cv2.resize(a, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(im, cs, -1, (255, 255, 255), 1)
    top = np.zeros((28, im.shape[1], 3), np.uint8)
    cv2.putText(top, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([top, im])


def text_height(lines: list[str], swatches=()) -> int:
    """Picture rows text_panel needs."""
    return 22 + 20 * len(swatches) + 6 + 19 * len(lines)


def text_panel(lines: list[str], shape: tuple[int, int], swatches=()) -> np.ndarray:
    import cv2
    im = np.zeros(shape + (3,), np.uint8)
    y = 22
    for name, c in swatches:
        cv2.rectangle(im, (8, y - 11), (22, y + 1), c, -1)
        cv2.putText(im, name, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        y += 20
    y += 6
    for s in lines:
        cv2.putText(im, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        y += 19
    return im


def height_overlay(color, depth_m, K, T_cl, L, h, hmax: float) -> np.ndarray:
    """LiDAR points the camera can see (not > 3 cm behind its surface, or in its holes), coloured by height."""
    import cv2
    from grasp.lidar_calib import apply
    im = (color * 0.6).astype(np.uint8)
    pc = apply(T_cl, L)
    ok = pc[:, 2] > 0.2
    pc, h = pc[ok], h[ok]
    u, v = np.round(pc[:, :2] / pc[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(int).T
    ok = (u >= 0) & (u < im.shape[1]) & (v >= 0) & (v < im.shape[0])
    u, v, z, h = u[ok], v[ok], pc[ok, 2], h[ok]
    dc = depth_m[v, u]
    show = (dc <= 0) | (z - dc < 0.03)
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]
    im[v[show], u[show]] = lut[np.clip(255 * h[show] / hmax, 0, 255).astype(int)]
    return im


def read_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def resolve_model(p: str) -> str:
    """GRASP_SHEET_SEG is relative to a checkout: this one, else Shreyan's (read only)."""
    for base in ("", REPO, os.path.expanduser("~/projects/YAM_grasping_and_recog")):
        q = os.path.join(base, p) if base else p
        if os.path.exists(q):
            return q
    raise SystemExit(f"[lidar-overlay] sheet model {p} not found")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cap", default=None, help="read this folder (lidar.npz + camera files) instead of a new capture")
    ap.add_argument("--out", default=None, help="output folder (default grasp/runs/lidarview_YYYYmmdd_HHMMSS)")
    ap.add_argument("--serial", default=None, help="stand D435i serial (default GRASP_CAMERA_SERIAL)")
    ap.add_argument("--seconds", type=float, default=1.0, help="LiDAR snapshot length (10 scans per second)")
    ap.add_argument("--frames", type=int, default=1, help="camera: 1 = the sheet loop's frame, N = median of N frames")
    ap.add_argument("--tries", type=int, default=3, help="--frames 1: best of this many camera frames")
    ap.add_argument("--calib", default=None, help="T_base_lidar file (default: the installed grasp/config/T_base_lidar.json)")
    ap.add_argument("--cell", type=float, default=0.01, help="grid cell [m]")
    ap.add_argument("--hmax", type=float, default=0.15, help="top of the height colour scale [m]")
    ap.add_argument("--arm-radius", type=float, default=0.22, help="leave out cells this close to the base (folded arm)")
    ap.add_argument("--lidar-min-dist", type=float, default=None,
                    help="leave LiDAR points this close to the LiDAR (horizontally) out of the grids [m] "
                         "(default lidar_fuse.LIDAR_MIN_DIST; it reads 1-2 cm high there)")
    ap.add_argument("--sheet", action="store_true", help="also give the numbers on the sheet (runs GRASP_SHEET_SEG)")
    ap.add_argument("--sheet-model", default=os.environ.get("GRASP_SHEET_SEG", ""))
    ap.add_argument("--ref", default=None, help="LiDAR scan saved with the calibration (default: lidar.npz in the "
                    "calibration's capture folder)")
    ap.add_argument("--no-track", action="store_true", help="no room alignment: the calibration (or the last good pose) "
                    "as it is, if the IMU and the camera confirm it")
    ap.add_argument("--no-last-good", action="store_true", help="do not use the last good scan (grasp/lidar_pose.py)")
    a = ap.parse_args(argv)
    import cv2
    from grasp import lidar_calib as lc
    from grasp import lidar_fuse as lf
    from grasp import lidar_pose as lp
    from grasp import lidar_view as lv
    from grasp import sheet_frame
    from grasp.capture import load_capture
    from grasp.tools.lidar_calib import T_BASE_CAM, T_BASE_LIDAR, cmd_capture, overlay

    out = a.out or os.path.join(REPO, "grasp", "runs", time.strftime("lidarview_%Y%m%d_%H%M%S"))
    src = a.cap or out
    if not a.cap:
        if not (a.serial or os.environ.get("GRASP_CAMERA_SERIAL")):
            print("[lidar-overlay] no camera serial: source grasp/config/sites/<site>.env (GRASP_CAMERA_SERIAL) or pass "
                  "--serial (otherwise the first RealSense found is used, which can be the wrist camera)", flush=True)
            return 2
        rc = cmd_capture(argparse.Namespace(out=out, seconds=a.seconds, no_imu=True, tries=a.tries, serial=a.serial,
                                            min_valid=0.93, frames=a.frames))
        if rc:
            return rc
        from grasp.lidar import LidarClient        # a second LiDAR snapshot after the camera frame: did the scene move?
        snap2 = LidarClient().snapshot(seconds=a.seconds)
        np.savez_compressed(os.path.join(out, "lidar_after.npz"), points=snap2.points, intensity=snap2.intensity,
                            stamps=snap2.stamps)
    os.makedirs(out, exist_ok=True)
    d = out
    color, depth_m, K = load_capture(src)
    lz = np.load(os.path.join(src, "lidar.npz"))
    lid = {k: lz[k] for k in lz.files}
    meta_p = os.path.join(src, "meta.json")
    meta = read_json(meta_p) if os.path.exists(meta_p) else {}
    T_bc = np.array(meta["T_base_cam"]) if "T_base_cam" in meta else np.array(read_json(T_BASE_CAM)["T_base_cam"])
    calib = a.calib or T_BASE_LIDAR
    calib_doc = read_json(calib)

    # the LiDAR's box gets bumped (12-10: 3 deg within 15 min, 4 mm at 13:10): its pose for this capture comes from
    # aligning the room with the calibration's scan (or the last good one), checked against the camera
    # (grasp/lidar_pose.py); with no pose passing, the LiDAR is left out
    ref_p = a.ref or os.path.join(calib_doc.get("capture", ""), "lidar.npz")
    ref = None
    if os.path.isfile(ref_p):
        rz = np.load(ref_p)
        ref = {"points": rz["points"], "gravity": rz["gravity"] if "gravity" in rz.files else None}
    elif not a.no_track:
        print(f"[lidar-overlay] warning: no reference scan for the calibration ({ref_p})", flush=True)
    last_good = None if a.no_last_good else lp.load_last_good()
    after_p = os.path.join(src, "lidar_after.npz")
    after = np.load(after_p)["points"] if os.path.exists(after_p) else None
    view = lv.build(depth_m, K, T_bc, lid, calib_doc, ref, last_good, a.cell, a.arm_radius, a.lidar_min_dist,
                    track_room=not a.no_track, lidar_after=after)
    s, f, cam, lidS, area = view.s, view.f, view.cam, view.lid, view.area
    print("[lidar-overlay] " + " / ".join(view.pose.lines()), flush=True)
    if not a.cap and lp.save_last_good(view.pose, view.L, lid.get("gravity"), os.path.abspath(src)):
        s["pose"]["saved_as_last_good"] = lp.LAST_GOOD
    if ((s.get("scene_motion") or {}).get("moved_pct") or 0) > 5:
        print(f"[lidar-overlay] warning: the scene moved during the capture ({s['scene_motion']['moved_pct']}% of the "
              f"cells by > 1 cm, median {s['scene_motion']['median_mm']} mm): wait until it settles and capture again",
              flush=True)
    sheet_area = None
    if a.sheet:
        from grasp.sheet_seg import SheetSegmenter
        mask = SheetSegmenter(resolve_model(a.sheet_model)).mask(color)
        cv2.imwrite(os.path.join(d, "sheet_mask.png"), (mask * 255).astype(np.uint8))
        sheet_area = lv.sheet_cells(view, mask)
        s["sheet"] = lf.summary(cam, lidS, f, sheet_area, cam_med=view.cam_med, lid_med=view.lid_med)
    T_bl, L, min_dist, k = view.T_bl, view.L, view.min_dist, lf.display_turn(T_bc)
    T_cl = np.linalg.inv(T_bc) @ T_bl
    hl = view.heights(lc.apply(T_bl, L))

    # pictures
    left = height_overlay(color, depth_m, K, T_cl, L, hl, a.hmax)
    right = overlay(color, depth_m, K, T_cl, L)
    pts = sheet_frame.polygon().reshape(-1, 1, 2) if os.path.exists(sheet_frame.CONFIG) else None
    for im, t in ((left, f"LiDAR height above the table (0-{100 * a.hmax:.0f} cm, blue to red)"),
                  (right, "LiDAR - camera depth: green 1 cm, yellow 2 cm, red worse, blue = camera hole")):
        if pts is not None:
            cv2.polylines(im, [pts], True, (255, 255, 255), 1)
        cv2.rectangle(im, (0, 0), (im.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(im, t, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(d, "overlay.png"), np.hstack([left, right]))
    iv = lidS.value[np.isfinite(lidS.value) & area]
    i_lo, i_hi = (np.percentile(iv, [2, 98]) if len(iv) else (0.0, 1.0))
    hm = f"0-{100 * a.hmax:.0f} cm"
    panels = [panel(heat(cam.top, 0, a.hmax), area, k, f"camera height ({hm})"),
              panel(heat(lidS.top, 0, a.hmax), area, k, f"LiDAR height ({hm})"),
              panel(heat(f["fused"], 0, a.hmax), area, k, "merged: camera + LiDAR in its holes"),
              panel(diff_picture(cam, lidS, f), area, k, "where they differ"),
              panel(heat(lidS.value, i_lo, i_hi), area, k, f"LiDAR intensity ({i_lo:.0f}-{i_hi:.0f})")]
    lines = [f"camera sees {s['camera_cover_pct']}% of the area, LiDAR {s['lidar_cover_pct']}%",
             f"camera holes {s['camera_holes_pct']}%; LiDAR fills {s['lidar_fills_of_holes_pct']}% of them",
             f"raised cells {s['raised_cells']}, of them {s['raised_filled_by_lidar_cells']} only from the LiDAR",
             f"where both see: |LiDAR-camera| median {s['agree_median_mm']} mm, 95% {s['agree_p95_mm']} mm",
             f"  per-cell medians: {s.get('agree_cell_median_mm')} mm, 95% {s.get('agree_cell_p95_mm')} mm",
             f"LiDAR higher: {s['lidar_higher_cells']}, under: {s['lidar_under_cells']}, "
             f"hollow: {s['lidar_hollow_cells']} cells",
             f"intensity table {s['intensity_table_median']}, raised {s['intensity_raised_median']}",
             *view.pose.lines(),
             f"table tilt vs base z {view.tilt_deg:.2f} deg; cell {100 * a.cell:.0f} cm; LiDAR > {100 * min_dist:.0f} cm "
             "from itself",
             "seen from above, the stand camera looks up"]
    if "sheet" in s:
        lines.insert(6, f"sheet: {s['sheet']['area_cells']} cells, holes {s['sheet']['camera_holes_pct']}%, "
                        f"LiDAR fills {s['sheet']['lidar_fills_of_holes_pct']}% of them")
    ph, pw = panels[0].shape[:2]
    th = max(ph, text_height(lines, DIFF_COLOURS))                    # the bottom row grows to fit the text
    panels[3:] = [np.vstack([p, np.zeros((th - ph, pw, 3), np.uint8)]) for p in panels[3:]]
    panels.append(text_panel(lines, (th, pw), DIFF_COLOURS))
    cv2.imwrite(os.path.join(d, "topdown.png"), np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])]))

    np.savez_compressed(os.path.join(d, "fused.npz"), lo=view.lo, cell=a.cell, area=area, camera_n=cam.n, camera_top=cam.top,
                        lidar_n=lidS.n, lidar_top=lidS.top, lidar_bottom=lidS.bottom, lidar_intensity=lidS.value,
                        fused=f["fused"], source=f["source"], higher=f["higher"], under=f["under"],
                        hollow=f["hollow"], camera_bottom=cam.bottom, camera_median=view.cam_med,
                        lidar_median=view.lid_med, flat=view.flat, lidar_ok=view.lidar_ok,
                        sheet_area=sheet_area if sheet_area is not None else np.zeros(0, bool),
                        table_n=view.n_t, table_d=view.d_t, T_base_lidar=T_bl, T_base_cam=T_bc)
    s.update({"capture": os.path.abspath(src), "calib": os.path.abspath(calib),
              "T_base_lidar_used": T_bl.round(6).tolist(), "frames": meta.get("camera_frames", a.frames),
              "table_tilt_deg": round(view.tilt_deg, 2), "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    with open(os.path.join(d, "summary.json"), "w") as fh:
        json.dump(s, fh, indent=1)
    print("[lidar-overlay] " + "\n[lidar-overlay] ".join(lines[:9]), flush=True)
    print(f"[lidar-overlay] wrote {d}/overlay.png, topdown.png, fused.npz, summary.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
