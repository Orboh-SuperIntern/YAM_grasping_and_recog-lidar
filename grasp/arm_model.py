"""Points on the YAM arm's surface, from the URDF's visual meshes placed by forward kinematics. **Moves nothing.**

Used by the pre-run calibration check (grasp/tools/station_calib.py): the arm is the one object whose shape and
position are known exactly in the base frame (joint encoders + URDF), so the LiDAR points that land on it tell
where the LiDAR really is.

    from grasp.arm_model import ArmModel
    m = ArmModel()                              # samples every link's mesh once (about 8 mm apart)
    P, N, link = m.points(q_rad)                # (n, 3) points and outward normals in the base frame, link index
    m.links                                     # link names, in the order of `link`

The meshes are urdf/yam/assets/*.stl (binary STL, metres), each placed by its <visual><origin> in its link's frame
(the same placement i2rt's MuJoCo model uses). Link frames come from ik/yam_ik.py (Pinocchio, the reduced 6-joint
model; the finger slides are locked at zero = FULLY OPEN, tips 89 mm apart: keep the gripper open while the LiDAR
looks at the arm).
"""
from __future__ import annotations

import os
import struct
import xml.etree.ElementTree as ET

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
URDF = os.path.join(REPO, "urdf", "yam", "yam.urdf")
SPACING = 0.008      # target distance between sampled surface points [m]


def read_stl(path: str) -> np.ndarray:
    """Binary STL → (T, 3, 3) triangle vertices [m]."""
    with open(path, "rb") as f:
        b = f.read()
    n = struct.unpack("<I", b[80:84])[0]
    if len(b) != 84 + 50 * n:
        raise ValueError(f"{path}: not a binary STL")
    rec = np.frombuffer(b[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n)
    return rec["v"].astype(np.float64)


def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    """URDF rpy (fixed axes x, then y, then z) → rotation matrix."""
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def visuals(urdf: str = URDF) -> list[tuple[str, np.ndarray, str]]:
    """[(link name, T_link_mesh 4x4, mesh path)] for every link with a mesh visual."""
    out = []
    for link in ET.parse(urdf).getroot().iter("link"):
        for vis in link.findall("visual"):
            mesh = vis.find("geometry/mesh")
            if mesh is None:
                continue
            o = vis.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            T = np.eye(4); T[:3, :3] = rpy_matrix(*rpy); T[:3, 3] = xyz
            out.append((link.get("name"), T, os.path.join(os.path.dirname(urdf), mesh.get("filename"))))
    return out


def sample_surface(tris: np.ndarray, spacing: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted random points on a triangle mesh, about `spacing` apart, with the face normals."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    keep = area > 1e-12
    a, b, c, cr, area = a[keep], b[keep], c[keep], cr[keep], area[keep]
    n = max(20, int(area.sum() / spacing ** 2))
    k = rng.choice(len(area), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    P = (1 - s)[:, None] * a[k] + (s * (1 - r2))[:, None] * b[k] + (s * r2)[:, None] * c[k]
    N = cr[k] / np.linalg.norm(cr[k], axis=1, keepdims=True)
    return P, N


class ArmModel:
    def __init__(self, ik=None, urdf: str = URDF, spacing: float = SPACING, seed: int = 0):
        if ik is None:
            from ik.yam_ik import YamIK
            ik = YamIK()
        self.ik = ik
        rng = np.random.default_rng(seed)
        self.links: list[str] = []
        self._pts: list[np.ndarray] = []      # per link, in the link's frame
        self._nrm: list[np.ndarray] = []
        for link, T, path in visuals(urdf):
            P, N = sample_surface(read_stl(path), spacing, rng)
            self.links.append(link)
            self._pts.append(P @ T[:3, :3].T + T[:3, 3])
            self._nrm.append(N @ T[:3, :3].T)

    def link_T(self, q, link: str) -> np.ndarray:
        """T_base_link for joint angles q [rad]."""
        return self.ik.fk_T(np.asarray(q, dtype=float), link)

    def points(self, q, links=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Surface points, normals and link index in the base frame for q [rad]; `links` limits to those names."""
        P, N, L = [], [], []
        for i, name in enumerate(self.links):
            if links is not None and name not in links:
                continue
            T = self.link_T(q, name)
            P.append(self._pts[i] @ T[:3, :3].T + T[:3, 3])
            N.append(self._nrm[i] @ T[:3, :3].T)
            L.append(np.full(len(self._pts[i]), i))
        return np.vstack(P), np.vstack(N), np.concatenate(L)
