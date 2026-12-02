#!/usr/bin/env python3
"""Live view of the fixed camera in a browser, with the arm's base frame drawn on the table, and click-to-mark spots.
**The arm does not move.** (Holds the camera: stop it before capture.py / run_pipeline.sh.)

    python grasp/tools/live_view.py            # then open http://<this machine>:8090  (from the PC: http://192.168.55.1:8090)

Overlay (base frame of the YAM, metres, on the table plane z = GRASP_FLOOR_Z):
  white grid every 10 cm (labelled), yellow = pick area GRASP_BAND, red = keep-out boxes GRASP_KEEPOUT_BOXES,
  cyan = arm base, green = bins from GRASP_BINS, magenta = spots marked in this page.
Click on the image to mark a spot under the chosen label: its base-frame x,y (ray from the camera through the pixel,
intersected with the table plane) is saved to grasp/runs/marks.json, and the page shows the GRASP_BINS line to use.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from grasp import arm as armcfg  # noqa: E402
from grasp.plan import t_base_cam  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MARKS = os.path.join(REPO, "grasp", "runs", "marks.json")

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>YAM camera</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{font-family:system-ui,sans-serif;margin:12px;background:#111;color:#eee}
img{max-width:100%;cursor:crosshair;border:1px solid #444}#bar{margin:8px 0;display:flex;gap:8px;flex-wrap:wrap;align-items:center}
select,input,button{font-size:15px;padding:4px 8px}code{background:#222;padding:4px 6px;display:block;margin-top:6px;white-space:pre-wrap}
td,th{padding:2px 10px;text-align:left}</style></head><body>
<div id="bar">Label for the next click:
<select id="lab"><option>metal</option><option>wood</option><option>composite</option><option>other</option></select>
<input id="custom" placeholder="or type a name" size="12">
<button onclick="fetch('/clear').then(load)">clear marks</button> <span id="msg"></span></div>
<img id="v" src="/stream">
<h3>Marked spots (base frame, m)</h3><table id="t"></table>
<div>Bins line for grasp/config/sites/yam-lab.env:<code id="bins"></code></div>
<script>
const v=document.getElementById('v');
v.addEventListener('click',e=>{const r=v.getBoundingClientRect();
 const u=Math.round((e.clientX-r.left)*v.naturalWidth/r.width), w=Math.round((e.clientY-r.top)*v.naturalHeight/r.height);
 const lab=document.getElementById('custom').value.trim()||document.getElementById('lab').value;
 fetch(`/click?u=${u}&v=${w}&label=${encodeURIComponent(lab)}`).then(r=>r.json()).then(j=>{
  document.getElementById('msg').textContent=j.error?j.error:`${j.label}: x ${j.x.toFixed(3)}, y ${j.y.toFixed(3)}`;load();});});
function load(){fetch('/marks').then(r=>r.json()).then(j=>{
 document.getElementById('t').innerHTML='<tr><th>label</th><th>x</th><th>y</th><th>dist from base</th></tr>'+
  Object.entries(j.marks).map(([k,m])=>`<tr><td>${k}</td><td>${m.x.toFixed(3)}</td><td>${m.y.toFixed(3)}</td><td>${Math.hypot(m.x,m.y).toFixed(2)}</td></tr>`).join('');
 document.getElementById('bins').textContent=j.bins_line||'(mark metal / wood / composite)';});}
load();
</script></body></html>"""


class Cam:
    """Latest aligned colour + depth frame from the fixed RealSense (background thread)."""

    def __init__(self, serial: str | None, fps: int = 15):
        import pyrealsense2 as rs
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, fps)
        prof = self.pipe.start(cfg)
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        i = prof.get_stream(rs.stream.color).as_video_stream_profile().intrinsics
        self.K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1.0]])
        self.color = None
        self.depth = None
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            fs = self.align.process(self.pipe.wait_for_frames())
            c = np.asanyarray(fs.get_color_frame().get_data()).copy()
            d = np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32) * self.scale
            with self.lock:
                self.color, self.depth = c, d


class Overlay:
    def __init__(self, K, T_bc, floor_z):
        self.K, self.T, self.z = K, T_bc, floor_z
        self.Tcb = np.linalg.inv(T_bc)

    def px(self, P):
        """base-frame points (N,3) → pixel coords (N,2), NaN behind the camera."""
        P = np.asarray(P, float).reshape(-1, 3)
        C = P @ self.Tcb[:3, :3].T + self.Tcb[:3, 3]
        uv = (C @ self.K.T)[:, :2] / C[:, 2:3]
        uv[C[:, 2] <= 0.05] = np.nan
        return uv

    def table_xy(self, u, v):
        """pixel → base-frame point on the table plane."""
        ray = self.T[:3, :3] @ (np.linalg.inv(self.K) @ [u, v, 1.0])
        o = self.T[:3, 3]
        if abs(ray[2]) < 1e-6:
            return None
        t = (self.z - o[2]) / ray[2]
        return None if t <= 0 else o + t * ray

    def line(self, img, a, b, col, w=1, n=20):
        pts = self.px(np.linspace(a, b, n))
        ok = ~np.isnan(pts).any(1)
        pts = pts[ok].astype(int)
        if len(pts) > 1:
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, col, w, cv2.LINE_AA)

    def label(self, img, P, text, col, scale=0.4):
        uv = self.px([P])[0]
        if not np.isnan(uv).any() and 0 <= uv[0] < img.shape[1] and 0 <= uv[1] < img.shape[0]:
            cv2.putText(img, text, (int(uv[0]) + 3, int(uv[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, text, (int(uv[0]) + 3, int(uv[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)
            return uv
        return None

    def dot(self, img, P, col, r=6):
        uv = self.px([P])[0]
        if not np.isnan(uv).any():
            cv2.circle(img, (int(uv[0]), int(uv[1])), r, (0, 0, 0), -1)
            cv2.circle(img, (int(uv[0]), int(uv[1])), r - 2, col, -1)

    def draw(self, img, marks):
        z = self.z
        for x in np.arange(-0.6, 0.81, 0.1):  # grid
            self.line(img, [x, -0.9, z], [x, 0.3, z], (200, 200, 200))
        for y in np.arange(-0.9, 0.31, 0.1):
            self.line(img, [-0.6, y, z], [0.8, y, z], (200, 200, 200))
        for x in np.arange(-0.6, 0.81, 0.2):
            for y in np.arange(-0.8, 0.21, 0.2):
                self.label(img, [x, y, z], f"{x:+.1f},{y:+.1f}", (255, 255, 255), 0.33)
        self.dot(img, [0, 0, z], (255, 255, 0), 8)  # arm base
        self.label(img, [0, 0, z], "BASE", (255, 255, 0), 0.5)
        self.line(img, [0, 0, z], [0.15, 0, z], (0, 0, 255), 2); self.label(img, [0.15, 0, z], "+x", (0, 0, 255), 0.5)
        self.line(img, [0, 0, z], [0, 0.15, z], (0, 255, 0), 2); self.label(img, [0, 0.15, z], "+y", (0, 255, 0), 0.5)
        band = os.environ.get("GRASP_BAND", "none")
        if band != "none":
            x0, x1, y0, y1 = map(float, band.split(","))
            c = [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z], [x0, y0, z]]
            for a, b in zip(c[:-1], c[1:]):
                self.line(img, a, b, (0, 220, 255), 2)
            self.label(img, [x0, y1, z], "pick area", (0, 220, 255), 0.45)
        for b in armcfg.keepout_boxes():
            x0, x1, y0, y1, z0, z1 = b
            for zz in (max(z0, z), z1):
                c = [[x0, y0, zz], [x1, y0, zz], [x1, y1, zz], [x0, y1, zz], [x0, y0, zz]]
                for a, bb in zip(c[:-1], c[1:]):
                    self.line(img, a, bb, (0, 0, 255), 2)
            for xx, yy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
                self.line(img, [xx, yy, max(z0, z)], [xx, yy, z1], (0, 0, 255), 1)
            self.label(img, [(x0 + x1) / 2, (y0 + y1) / 2, z1], "keep-out", (0, 0, 255), 0.45)
        for part in (os.environ.get("GRASP_BINS") or "").split(";"):
            if part.strip():
                k, v = part.split(":")
                x, y = map(float, v.split(","))
                self.dot(img, [x, y, z], (0, 255, 0))
                self.label(img, [x, y, z], f"bin {k.strip()}", (0, 255, 0), 0.5)
        for k, m in marks.items():
            self.dot(img, [m["x"], m["y"], z], (255, 0, 255))
            self.label(img, [m["x"], m["y"], z], f"{k} ({m['x']:+.2f},{m['y']:+.2f})", (255, 0, 255), 0.45)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--fps", type=int, default=15)
    a = ap.parse_args()
    cam = Cam(os.environ.get("GRASP_CAMERA_SERIAL"), a.fps)
    ov = Overlay(cam.K, t_base_cam(), float(os.environ.get("GRASP_FLOOR_Z", "0")))
    marks = json.load(open(MARKS)) if os.path.exists(MARKS) else {}
    lock = threading.Lock()

    def save():
        os.makedirs(os.path.dirname(MARKS), exist_ok=True)
        with open(MARKS, "w") as f:
            json.dump(marks, f, indent=1)

    def bins_line():
        parts = [f"{k}:{marks[k]['x']:.3f},{marks[k]['y']:.3f}" for k in ("metal", "wood", "composite") if k in marks]
        return f'GRASP_BINS="{";".join(parts)}"' if parts else ""

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _json(self, obj):
            b = json.dumps(obj).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/":
                b = PAGE.encode()
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            elif url.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame"); self.end_headers()
                try:
                    while True:
                        with cam.lock:
                            img = None if cam.color is None else cam.color.copy()
                        if img is None:
                            time.sleep(0.05); continue
                        with lock:
                            ov.draw(img, dict(marks))
                        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode()
                                         + b"\r\n\r\n" + jpg.tobytes() + b"\r\n")
                        time.sleep(1.0 / a.fps)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            elif url.path == "/click":
                u, v = float(q["u"]), float(q["v"])
                P = ov.table_xy(u, v)
                if P is None:
                    return self._json({"error": "that pixel does not look at the table"})
                lab = q.get("label", "other")[:40]
                with cam.lock:
                    d = None if cam.depth is None else float(cam.depth[int(np.clip(v, 0, 479)), int(np.clip(u, 0, 639))])
                with lock:
                    marks[lab] = {"x": float(P[0]), "y": float(P[1]), "u": u, "v": v, "depth_m": d,
                                  "t": time.strftime("%Y-%m-%d %H:%M:%S")}
                    save()
                print(f"[live] {lab}: x {P[0]:+.3f} y {P[1]:+.3f}  (pixel {u:.0f},{v:.0f})", flush=True)
                self._json({"label": lab, "x": float(P[0]), "y": float(P[1])})
            elif url.path == "/marks":
                with lock:
                    self._json({"marks": marks, "bins_line": bins_line()})
            elif url.path == "/clear":
                with lock:
                    marks.clear(); save()
                self._json({"ok": True})
            else:
                self.send_error(404)

    import signal
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # pkill → stop the camera cleanly (a killed stream left
    signal.signal(signal.SIGINT, signal.default_int_handler)   # the D435i needing a hardware reset, 2026-12-02)
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), H)
    print(f"[live] http://0.0.0.0:{a.port}  (from the PC: http://192.168.55.1:{a.port})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            cam.pipe.stop()
        except Exception:  # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
