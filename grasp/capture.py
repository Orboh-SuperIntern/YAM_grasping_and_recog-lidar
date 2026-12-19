#!/usr/bin/env python3
"""Step 1: capture a point cloud with the fixed RealSense D435i on its stand (aligned color+depth + post-processing filters).

The pipeline/align setup comes from ik/detect_okra.py:make_pipeline. Here spatial/temporal/hole-filling
filters are added and depth is turned into a point cloud (camera optical frame, metres).

Usage (on the collection PC, with no other process holding the camera):
    python grasp/capture.py --out grasp/runs/cap_$(date +%H%M%S)
    → writes <out>/scene.ply  color.png  depth.npy(m)  intrinsics.json

Notes:
- The D435i is exclusive to one process. Stop record / stream_chest first.
- Keep the object at least ~30 cm from the camera (depth isn't returned below the minimum range).
- Capture with the arm in its rest pose (GRASP_REST), out of the way of the objects.
- GRASP_CAMERA_SERIAL selects the camera; unset = the first RealSense found.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

CHEST_SERIAL = os.environ.get("GRASP_CAMERA_SERIAL") or os.environ.get("GRASP_CHEST_SERIAL") or ""  # "" = first RealSense found


def capture(serial: str = CHEST_SERIAL, w: int = 640, h: int = 480, fps: int = 30,
            warmup: int = 30, temporal_frames: int = 10, preset: str | None = None, hole_fill: bool = True,
            tries: int = 4):
    """Return (color_bgr[H,W,3] uint8, depth_m[H,W] float32, K[3,3], intr_dict).
    2026-11-22 21:41: since a third RealSense (right wrist D405) was plugged in, some chest captures came back with
    more than half of the depth at 65.5 m (an invalid frame): every capture is checked and taken again (up to `tries`)."""
    for k in range(tries):
        try:
            out = _capture_once(serial, w, h, fps, warmup, temporal_frames, preset, hole_fill)
        except RuntimeError as e:
            # 2026-12-02 (Orin): after another process holding the camera was killed, the D435i refused the 640x480
            # mode / sent no frames until a hardware reset
            if k == tries - 1:
                raise
            print(f"[capture] camera error ({str(e).strip().splitlines()[0][:80]}): hardware reset and retry", flush=True)
            hardware_reset(serial)
            continue
        d = out[1]; v = d[d > 0]
        bad = float((v > 5.0).mean()) if len(v) else 1.0
        if bad < 0.05 and len(v) > 0.3 * d.size:
            return out
        print(f"[capture] depth frame looks broken ({bad*100:.0f} % beyond 5 m, {len(v)/d.size*100:.0f} % valid): again ({k + 1}/{tries})", flush=True)
    raise SystemExit("[capture] the depth stays broken: check the camera cable / USB")


def hardware_reset(serial: str = "", wait_s: float = 8.0) -> None:
    """Reboot the RealSense (no motion; ~5 s until it enumerates again)."""
    import pyrealsense2 as rs
    for d in rs.context().devices:
        if not serial or d.get_info(rs.camera_info.serial_number) == serial:
            d.hardware_reset()
            break
    time.sleep(wait_s)


def capture_median(serial: str = CHEST_SERIAL, w: int = 640, h: int = 480, fps: int = 30, warmup: int = 30,
                   frames: int = 30, min_valid: float = 0.7, spread_m: float = 0.008, spread_rel: float = 0.01):
    """Depth that holds still: the per-pixel median of `frames` raw depth frames (aligned to colour), kept only where
    the pixel is valid in >= min_valid of the frames and its spread (half the 16-84 % range) is <= spread_m +
    spread_rel * depth; 0 elsewhere. On 12-10 single frames of a still scene differed by > 2 cm at 5 % of the points
    (clear plastic, edges), which moved the LiDAR calibration by 2.6 deg between captures.
    Thresholds from a 12-10 measurement of the still table scene at 0.77 m: the spread is 2 mm typical and <= 6 mm for
    99 % of the near pixels in a good period; in bad periods (cause not found, the D405 has no projector) far more.
    Returns (color, depth_m, K, intrinsics dict, stats)."""
    import pyrealsense2 as rs

    pipe, cfg = rs.pipeline(), rs.config()
    if serial:
        cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
    cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
    prof = pipe.start(cfg)
    try:
        sn = prof.get_device().get_info(rs.camera_info.serial_number)
        depth_scale = prof.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        for _ in range(warmup):  # auto-exposure settling
            pipe.wait_for_frames()
        stack, color_f = [], None
        for _ in range(frames):
            fs = align.process(pipe.wait_for_frames())
            stack.append(np.asanyarray(fs.get_depth_frame().get_data()).copy())
            color_f = fs.get_color_frame()
        intr = color_f.profile.as_video_stream_profile().intrinsics
        color = np.asanyarray(color_f.get_data()).copy()
    finally:
        pipe.stop()
    z = np.stack(stack).astype(np.float32) * depth_scale
    z[z <= 0] = np.nan
    valid_frac = np.mean(np.isfinite(z), axis=0)
    med, lo, hi = nan_quantiles(z, (0.5, 0.16, 0.84))
    keep = (valid_frac >= min_valid) & ((hi - lo) / 2 <= spread_m + spread_rel * med)
    depth_m = np.where(keep, med, 0.0).astype(np.float32)
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float64)
    intr_d = {"width": intr.width, "height": intr.height, "fx": intr.fx, "fy": intr.fy,
              "ppx": intr.ppx, "ppy": intr.ppy, "model": str(intr.model), "coeffs": list(intr.coeffs),
              "depth_scale": depth_scale, "serial": sn}
    stats = {"frames": frames, "valid_any": float(np.mean(valid_frac > 0)), "kept": float(np.mean(keep)),
             "dropped_flicker": float(np.mean((valid_frac > 0) & ~keep))}
    return color, depth_m, K, intr_d, stats


def nan_quantiles(z: np.ndarray, qs) -> list[np.ndarray]:
    """Per-pixel quantiles of a frame stack z (F, H, W) ignoring NaN: the same numbers as np.nanpercentile (linear
    interpolation; np.nanmedian for 0.5), NaN where a pixel has no valid frame. 2026-12-18: nanmedian + nanpercentile
    over 15 frames of 640x480 took 33 s of every 34 s capture on the Orin; one sort takes well under a second."""
    zs = np.sort(z, axis=0)                      # NaN sorts last
    n = np.isfinite(z).sum(axis=0)
    out = []
    for q in qs:
        pos = np.maximum(n - 1, 0) * q
        i0 = np.floor(pos).astype(np.intp)
        i1 = np.minimum(i0 + 1, np.maximum(n - 1, 0))
        f = (pos - i0).astype(z.dtype)
        a = np.take_along_axis(zs, i0[None], 0)[0]
        b = np.take_along_axis(zs, i1[None], 0)[0]
        v = a + (b - a) * f
        v[n == 0] = np.nan
        out.append(v)
    return out


def _capture_once(serial, w, h, fps, warmup, temporal_frames, preset, hole_fill):
    import pyrealsense2 as rs

    pipe = rs.pipeline()
    cfg = rs.config()
    if serial:
        cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
    cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
    prof = pipe.start(cfg)
    try:
        ds = prof.get_device().first_depth_sensor()
        sn = prof.get_device().get_info(rs.camera_info.serial_number)
        depth_scale = ds.get_depth_scale()
        if preset:  # e.g. "High Accuracy" / "Hand": drop low-confidence depth (shiny aluminium) instead of reporting floor depth there
            r = ds.get_option_range(rs.option.visual_preset)
            names = {ds.get_option_value_description(rs.option.visual_preset, i): i for i in range(int(r.min), int(r.max) + 1)}
            if preset not in names:
                raise SystemExit(f"[capture] unknown preset {preset!r}; have {list(names)}")
            for k in range(5):  # set_option right after start sometimes fails with "Resource temporarily unavailable"
                try:
                    ds.set_option(rs.option.visual_preset, names[preset]); break
                except RuntimeError:
                    if k == 4:
                        raise
                    time.sleep(0.3)
        align = rs.align(rs.stream.color)
        # Order follows the Intel recommendation: (decimation skipped to keep resolution) → depth→disparity
        # → spatial → temporal → disparity→depth → hole filling.
        to_disp, to_depth = rs.disparity_transform(True), rs.disparity_transform(False)
        spatial, temporal, holes = rs.spatial_filter(), rs.temporal_filter(), rs.hole_filling_filter(1)
        for _ in range(warmup):  # auto-exposure settling
            pipe.wait_for_frames()
        depth_f = color_f = None
        for _ in range(temporal_frames):  # let the temporal filter accumulate a few frames
            fs = align.process(pipe.wait_for_frames())
            d = fs.get_depth_frame()
            color_f = fs.get_color_frame()
            d = to_disp.process(d)
            d = spatial.process(d)
            d = temporal.process(d)
            d = to_depth.process(d)
            depth_f = holes.process(d) if hole_fill else d  # hole filling would paint floor depth into the dropped pixels
        intr = color_f.profile.as_video_stream_profile().intrinsics
        color = np.asanyarray(color_f.get_data()).copy()
        depth_m = np.asanyarray(depth_f.get_data()).astype(np.float32) * depth_scale
    finally:
        pipe.stop()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float64)
    intr_d = {"width": intr.width, "height": intr.height, "fx": intr.fx, "fy": intr.fy,
              "ppx": intr.ppx, "ppy": intr.ppy, "model": str(intr.model), "coeffs": list(intr.coeffs),
              "depth_scale": depth_scale, "serial": sn}
    return color, depth_m, K, intr_d


def depth_to_points(depth_m: np.ndarray, K: np.ndarray, color_bgr: np.ndarray | None = None,
                    zmin: float = 0.25, zmax: float = 2.0):
    """Depth image → (N,3) points in the camera optical frame (+x right, +y down, +z forward) and (N,3) RGB 0-1."""
    h, w = depth_m.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_m
    valid = np.isfinite(z) & (z > zmin) & (z < zmax)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pts = np.stack([x, y, z], axis=-1)[valid].astype(np.float32)
    rgb = None
    if color_bgr is not None:
        rgb = color_bgr[valid][:, ::-1].astype(np.float32) / 255.0
    return pts, rgb


def to_o3d(pts: np.ndarray, rgb: np.ndarray | None = None):
    import open3d as o3d

    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.astype(np.float64)))
    if rgb is not None:
        pc.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64))
    return pc


def save_capture(out_dir: str, color, depth_m, K, intr_d):
    """color.png / depth.npy / intrinsics.json are always written. scene.ply only when open3d is available (Thor doesn't have it)."""
    import cv2

    os.makedirs(out_dir, exist_ok=True)
    pts, rgb = depth_to_points(depth_m, K, color)
    cv2.imwrite(os.path.join(out_dir, "color.png"), color)
    np.save(os.path.join(out_dir, "depth.npy"), depth_m)
    with open(os.path.join(out_dir, "intrinsics.json"), "w") as f:
        json.dump({**intr_d, "K": K.tolist(), "t_unix": time.time()}, f, indent=2)
    try:
        import open3d as o3d
        o3d.io.write_point_cloud(os.path.join(out_dir, "scene.ply"), to_o3d(pts, rgb))
    except ImportError:
        print("[capture] no open3d, so scene.ply was skipped (depth.npy is enough to rebuild it)")
    return pts


def load_capture(cap_dir: str):
    """Read a saved capture back → (color_bgr, depth_m, K)."""
    import cv2

    color = cv2.imread(os.path.join(cap_dir, "color.png"))
    depth_m = np.load(os.path.join(cap_dir, "depth.npy"))
    with open(os.path.join(cap_dir, "intrinsics.json")) as f:
        K = np.array(json.load(f)["K"])
    return color, depth_m, K


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=f"grasp/runs/cap_{time.strftime('%Y%m%d_%H%M%S')}")
    ap.add_argument("--serial", default=CHEST_SERIAL)
    ap.add_argument("--view", action="store_true", help="show the result in the Open3D viewer")
    ap.add_argument("--warmup", type=int, default=30, help="frames dropped while auto-exposure settles")
    ap.add_argument("--temporal", type=int, default=10, help="frames accumulated by the temporal filter")
    ap.add_argument("--preset", default=None, help="D435 visual preset, e.g. 'High Accuracy' or 'Hand' (2026-11-21: on the bare aluminium bar "
                    "the default gives floor depth on half the top face; 'Hand' keeps 22%% of it at the right height)")
    ap.add_argument("--no-hole-fill", action="store_true", help="skip the hole-filling filter (keep dropped pixels empty)")
    a = ap.parse_args()
    color, depth_m, K, intr_d = capture(a.serial, warmup=a.warmup, temporal_frames=a.temporal,
                                        preset=a.preset, hole_fill=not a.no_hole_fill)
    pts = save_capture(a.out, color, depth_m, K, intr_d)
    print(f"saved {a.out}  points={len(pts)}  valid_depth={np.mean(depth_m > 0):.1%}")
    if a.view:
        import open3d as o3d
        o3d.visualization.draw_geometries([o3d.io.read_point_cloud(os.path.join(a.out, "scene.ply"))])


if __name__ == "__main__":
    main()
