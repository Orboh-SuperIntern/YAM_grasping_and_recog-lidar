"""Touch-down for the YAM: go straight down slowly until the table pushes back, then press lightly (Sun, 2026-12-10).

Why the position lag is the touch signal: i2rt runs a PD loop in each motor (MIT mode: effort ≈ feedforward +
kp·error − kd·velocity), so the measured torque says nothing the position error does not: a blocked arm shows as
its fingertips falling behind their command. Loose tarp pushes back far less than the table under it does.
Measured 12-10 18:16 (Sun pushed the held fingertips 94 mm down by hand above (0.10, −0.25), straight-down gripper;
press_20261210_181548/robot.mcap): the motor torques match kp × joint error through the arm's Jacobian (fit within
0.3 Nm); straight down the fingertips are stiff, 0.77 N/mm (1.3 mm/N, J2/J3 at kp 80; J4 hardly loads with a vertical
force), up to 72 N at 94 mm. Friction holds the arm anywhere within about ±8.5 mm (±6 N) of its command: 8.5 mm above
it before the push, 8.4 mm below after. (16:28, tilted 45°, it was about 5.9 mm/N, mostly J4 at kp 10.)
So, straight down: a press of 8 mm is about 6 N, the cap about 11 N, the backstop about 15 N, each ±6 N friction.

Rules (thresholds in grasp/config/contact.json, measured in the touch test, grasp/tools/touch_test.py):
- the descent runs at a steady speed (precomputed IK path, one row per 10 ms tick, grasp/yam_robot.py stream()).
- touch = a stall: while the command descends at cruise speed (at least `cruise_frac` of `speed` over the whole
  window), the lowest fingertip corner moved down less than `speed_ratio` of the commanded descent over the last
  `speed_window` ticks, for `hold_ticks` ticks in a row. Its measured height at the first of those ticks is the touch
  height. The size of the lag is NOT used. Real arm, 12-10 (free air, 10 mm/s, tests/data/touch_free_*):
    - the joints stick and slip: the fingertips stall about 0.25 s, then jump 2-3 mm (17:33);
    - friction holds the arm up to 9-12 mm above its command, and the lag creeps up 2-3 mm/s during a descent that
      started close to its command (17:50). A lag threshold (3 mm, then 6 mm) stopped 2 of 3, then 3 of 6 descents
      in mid air; the stall over 0.4 s stays quiet on all 9 (longest streak 1 tick of the 10 needed) and finds a hard
      stop 0.2-0.5 s after it starts.
    - inside the band table + [band_lo_mm, band_hi_mm] → "touch": the table (under the tarp) was found;
    - above the band → "high": something solid under the tarp: retreat, don't pinch;
    - below the band → "low": the table is not where it was calibrated: retreat.
- caps, checked from the first tick: lag above its baseline (median from `baseline_from_s` for `baseline_s`; the
  offset at the first tick until then) > `cap_lag_mm` or J4 lag > `cap_j4_deg` → "cap": hold the measured pose and
  retreat. A safety net only: friction alone moves the lag up to about 9 mm.
- the end of the path reached with no stall → "no_table": retreat; never pinch in the air. A stop near the end of
  the path is not trusted (friction stalls the arm as the command slows), so a touch descent always runs on to
  table − `backstop_mm`, past any table it may meet.
- the path never commands the lowest corner below table − `backstop_mm` (refused before moving).

Heights are above the table plane (n·p + d, n up), lowest of the 4 open fingertip corners (as plan.tip_corners).
numpy + ik.yam_ik (pinocchio) only, so it can be tested with grasp/fake_robot.py.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields

import numpy as np

from grasp import gripper as grip

HERE = os.path.dirname(os.path.abspath(__file__))
CONTACT_JSON = os.environ.get("GRASP_CONTACT_JSON", os.path.join(HERE, "config", "contact.json"))
TABLE_TOUCH_JSON = os.environ.get("GRASP_TABLE_TOUCH_JSON", os.path.join(HERE, "config", "table_touch.json"))
RATE_HZ = 100.0
J4 = 3  # index of the wrist joint that carries most of the compliance


@dataclass
class TouchConfig:
    speed: float = 0.010        # descent speed [m/s]
    ramp_s: float = 0.3         # speed ramp at both ends [s]
    baseline_from_s: float = 0.5  # lag baseline (for the cap) from this time ...
    baseline_s: float = 0.5     # ... for this long [s]
    speed_ratio: float = 0.2    # touch: measured / commanded descent over speed_window below this ...
    speed_window: int = 40      # ... ticks (stick-slip stalls last about 0.25 s)
    hold_ticks: int = 10        # ... for this many 10 ms ticks in a row
    cruise_frac: float = 0.8    # ... only while the command descends at >= this fraction of speed (not in the ramps)
    band_lo_mm: float = -10.0   # touch accepted from table + this ...
    band_hi_mm: float = 15.0    # ... to table + this [mm]
    cap_lag_mm: float = 15.0    # stop at this lag whatever happens (about 11 N straight down) [mm]
    cap_j4_deg: float = 3.0     # ... or this J4 lag [deg]
    press_mm: float = 8.0       # after a touch, command the lowest corner this far below the touch height [mm]
    backstop_mm: float = 20.0   # never command the lowest corner below table − this [mm]
    start_above_mm: float = 30.0  # the descent starts with the lowest corner this high [mm]
    retreat_mm: float = 30.0    # back up this far after any stop that is not a touch [mm]
    grip_s: float = 2.5         # the pinch: close this slowly, keeping the press [s]
    hold_min: float = 0.0055    # the gripper's settled reading (normalised) above this = tarp between the jaws.
                                # 12-10 S3 step 4: empty 0.0041 ± 0.0001, 1-4 layers 0.0070-0.0078, 8 layers
                                # 0.012-0.015; real pinches 0.0090, 0.0092 (both held). Its stall flag says nothing.
    squash_mm: float = 11.0     # "squash" (S6c-5, 12-15): a heaped tarp pushes back before the table does. The lag
                                # above the baseline at least this, while the fingertips are inside the tarp (below
                                # the height map's tarp surface - squash_margin_mm), = pinch here. 12-10 free air:
                                # at most 9.3 mm (friction creep); 12-15 17:34 tarp: 10 mm at +22 mm, cap at +17 mm
    squash_margin_mm: float = 10.0  # ... the fingertips at least this far below the tarp's surface [mm]
    squash_max_mm: float = 20.0  # ... and only this close to the table [mm]: 12-15/12-18, 19 squash pinches: under
                                # 20 mm 7 of 8 held 1+ layers through the drag; 31-61 mm 1 of 11 (4 thin, 6 empty).
                                # Higher up the descent goes on (the cap still stops a stiff heap)
    end_table_mm: float = 6.0   # squash allowed and the path ended with no stop, the fingertips measured at most this
    end_table_dl_mm: float = 4.0  # high over the touched table and the lag at least this above its baseline → "squash"
                                # there (12-18 14:27: a pose sagging 10 mm in free air + a soft heap's 4-5 mm ate the
                                # 20 mm backstop: the fingertips reached the table, 0.8 mm, dl 11 mm, as the command
                                # stopped; free-air descents end 35-42 mm up, so this can't fire in the air)
    thin_max: float = 0.0068    # a hold reading under this is a thin bite (S6a 19:17: 0.0061 caught a small bite;
                                # one layer reads 0.0070): open, press repinch_mm deeper, close again (S6b/S6c)
    repinch_on: bool = False    # 12-18: off. 8 re-pinches, none helped: 0.0064 → 0.0056 (4×), 0.0061 → 0.0056,
                                # 0.0055 → 0.0042 (lost), 0.0055 → 0.0055 (3×): opening lets go of what was caught
    repinch_mm: float = 4.0     # ... this much deeper than the press, never past the backstop [mm]
    kp: list = field(default_factory=list)  # gains the thresholds were measured with ([] = not checked)
    kd: list = field(default_factory=list)
    measured: str = ""          # where the numbers come from ("" = defaults, not yet measured on the arm)


def load_config(path: str = CONTACT_JSON) -> TouchConfig:
    if not os.path.exists(path):
        return TouchConfig()
    with open(path) as f:
        d = json.load(f)
    known = {f.name for f in fields(TouchConfig)}
    return TouchConfig(**{k: v for k, v in d.items() if k in known})


def save_config(cfg: TouchConfig, path: str = CONTACT_JSON) -> None:
    with open(path, "w") as f:
        json.dump(asdict(cfg), f, indent=1)


def check_gains(cfg: TouchConfig, gains) -> str | None:
    """None if the arm runs the gains the thresholds were measured with (or nothing to compare), else why not.
    The softness the lag rule relies on scales with 1/kp (a local i2rt copy has J4 kp 40, the Orin 10)."""
    if not cfg.kp or gains is None:
        return None
    kp, kd = gains
    if len(kp) < len(cfg.kp) or not np.allclose(kp[:len(cfg.kp)], cfg.kp) or \
            (cfg.kd and not np.allclose(kd[:len(cfg.kd)], cfg.kd)):
        return f"the arm runs kp {np.round(kp, 1).tolist()} kd {np.round(kd, 2).tolist()}, contact.json was measured " \
               f"with kp {cfg.kp} kd {cfg.kd}: redo the touch test (grasp/tools/touch_test.py) before touching"
    return None


# -- table plane ---------------------------------------------------------------------------------------------
def fit_plane(P: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares plane through points P (N >= 3, base frame): (unit normal pointing up, d, rms [m])."""
    P = np.asarray(P, float)
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c)
    n = vt[-1]
    if n[2] < 0:
        n = -n
    d = -float(n @ c)
    return n, d, float(np.sqrt(np.mean((P @ n + d) ** 2)))


def load_table(path: str = TABLE_TOUCH_JSON):
    """The touch-calibrated table plane (n, d) or None."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        t = json.load(f)
    return np.array(t["n"], float), float(t["d"])


def save_table(n, d, points, rms, source: str, path: str = TABLE_TOUCH_JSON) -> None:
    with open(path, "w") as f:
        json.dump({"n": np.asarray(n, float).tolist(), "d": float(d), "rms_m": float(rms),
                   "points": np.asarray(points, float).tolist(), "source": source}, f, indent=1)


# -- geometry ------------------------------------------------------------------------------------------------
def tip_corners(Tg: np.ndarray, half_x: float = grip.CORNER_X) -> np.ndarray:
    """The 4 outer fingertip corners (base) for a flange pose Tg; half_x = CORNER_X with the jaws open."""
    tip = Tg[:3, 3] + grip.TIP * Tg[:3, 2]
    return np.array([tip + sx * half_x * Tg[:3, 0] + sy * grip.CORNER_Y * Tg[:3, 1] for sx in (-1, 1) for sy in (-1, 1)])


def lowest_height(Tg: np.ndarray, n: np.ndarray, d: float, half_x: float = grip.CORNER_X) -> float:
    return float(np.min(tip_corners(Tg, half_x) @ n + d))


def touch_pose(xy, yaw_deg: float, n: np.ndarray, d: float, h: float, tilt_deg: float = 0.0) -> np.ndarray:
    """Flange pose with the jaws closing along yaw_deg (base xy plane), the approach tilted tilt_deg about the jaw
    axis only (both pads stay at the same height), and the lowest open fingertip corner h above the table at xy."""
    a = np.array([np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg)), 0.0])
    along = np.array([-a[1], a[0], 0.0])
    t = np.radians(tilt_deg)
    z = np.cos(t) * np.array([0.0, 0.0, -1.0]) + np.sin(t) * along
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = a, np.cross(z, a), z
    zt = float((-d - n[0] * xy[0] - n[1] * xy[1]) / n[2])
    T[:3, 3] = np.array([xy[0], xy[1], zt]) - grip.TIP * z
    T[2, 3] += (h - lowest_height(T, n, d)) / float(n[2])
    return T


# -- the descent path ----------------------------------------------------------------------------------------
@dataclass
class Path:
    Q: np.ndarray       # (N, 6) joint commands [rad], one per tick
    h: np.ndarray       # (N,) commanded lowest-corner height above the table [m]
    v: np.ndarray       # (N,) commanded vertical speed of it [m/s] (negative = down)
    T0: np.ndarray      # start flange pose


def speed_profile(dist: float, speed: float, ramp_s: float, rate: float = RATE_HZ) -> np.ndarray:
    """Distances s_k travelled at each tick for a trapezoid profile (ramp up, constant, ramp down) over dist."""
    a = speed / max(ramp_s, 1e-6)
    if dist < speed * ramp_s:          # too short to reach full speed: triangle
        speed = float(np.sqrt(dist * a))
        ramp_s = speed / a
    t_total = 2 * ramp_s + (dist - speed * ramp_s) / speed
    t = np.arange(0.0, t_total + 1e-9, 1.0 / rate)
    s = np.where(t < ramp_s, 0.5 * a * t ** 2,
                 np.where(t < t_total - ramp_s, 0.5 * speed * ramp_s + speed * (t - ramp_s),
                          dist - 0.5 * a * np.clip(t_total - t, 0, None) ** 2))
    s = np.clip(s, 0.0, dist)
    if s[-1] < dist:
        s = np.r_[s, dist]
    return s


def descend_path(ik, q_start, n, d, h_end: float, speed: float, ramp_s: float = 0.3, rate: float = RATE_HZ,
                 max_step_deg: float = 0.5) -> Path:
    """Straight down along −n (orientation kept) from the flange pose of q_start until the lowest open fingertip
    corner is h_end above the table. IK every tick, seeded from the previous one; raises ValueError if the path
    can't be followed smoothly (a joint would jump more than max_step_deg in one tick, or a pose does not solve)."""
    import pinocchio as pin
    n = np.asarray(n, float)
    q_start = ik.clamp(q_start)
    T0 = ik.fk_T(q_start)
    h0 = lowest_height(T0, n, d)
    dist = h0 - h_end
    if dist <= 0:
        raise ValueError(f"the fingertips are already {h0 * 1000:.0f} mm above the table, below the target "
                         f"{h_end * 1000:.0f} mm")
    s = speed_profile(dist, speed, ramp_s, rate)
    Q = np.zeros((len(s), 6))
    q = np.asarray(q_start, float)
    for k, sk in enumerate(s):
        T = T0.copy()
        T[:3, 3] -= sk * n
        q_new, ok, _, _ = ik.solve(pin.SE3(T[:3, :3].copy(), T[:3, 3].copy()), q, max_iter=100)
        if not ok or not ik.within_limits(q_new):
            raise ValueError(f"descent pose {sk * 1000:.0f} mm down does not solve")
        step = float(np.max(np.abs(np.rad2deg(q_new - q))))
        if k and step > max_step_deg:
            raise ValueError(f"descent path jumps {step:.1f} deg in one tick at {sk * 1000:.0f} mm down")
        Q[k] = q = q_new
    h = h0 - s
    v = np.gradient(h) * rate if len(h) > 1 else np.zeros(1)
    return Path(Q=Q, h=h, v=v, T0=T0)


# -- the monitor ---------------------------------------------------------------------------------------------
class TouchMonitor:
    """Watches a running descent (one update per tick) and says when and why to stop. See the module docstring."""

    def __init__(self, ik, path: Path, n, d, cfg: TouchConfig, rate: float = RATE_HZ,
                 squash_below_h: float | None = None):
        self.ik, self.path, self.n, self.d, self.cfg, self.rate = ik, path, np.asarray(n, float), float(d), cfg, rate
        # "squash" allowed only below this height [m] (the tarp's surface there minus the margin); None = never
        self.squash_below_h = squash_below_h
        self.k0 = int(round(cfg.baseline_from_s * rate))
        self.k1 = self.k0 + max(1, int(round(cfg.baseline_s * rate)))
        self.lag0 = self.j40 = None
        self.end_table = False      # "squash" given by finish(): the path ended with the fingertips on the table
        self.lag_start = self.j4_start = None  # offsets at the first tick: the caps use them until the baseline is ready
        self._buf_lag, self._buf_j4 = [], []
        self.h_meas, self.lag, self.j4, self.ratio = [], [], [], []
        self.run = self.max_run = 0
        self.h_first = self.p_first = None
        self.kind = None
        self.h_touch = self.p_touch = None
        self.k_stop = None
        self._p = None

    def _measure(self, k: int, q_meas) -> tuple[float, float]:
        C = tip_corners(self.ik.fk_T(q_meas))
        h = C @ self.n + self.d
        self._p = C[int(np.argmin(h))]
        return float(np.min(h)), float(np.rad2deg(q_meas[J4] - self.path.Q[k, J4]))

    def update(self, k: int, q_meas) -> str | None:
        """Feed tick k's measured joints; returns a stop reason (kind) or None to keep going."""
        hm, j4 = self._measure(k, q_meas)
        return self.update_h(k, hm, j4)

    def update_h(self, k: int, hm: float, j4: float) -> str | None:
        """Same as update() from the measured lowest-corner height [m] and J4 lag [deg] (replays of logs)."""
        c = self.cfg
        lag = hm - self.path.h[k]  # > 0: the fingertips are above where they were told to be
        if self.lag_start is None:
            self.lag_start, self.j4_start = lag, j4
        self.h_meas.append(hm); self.lag.append(lag); self.j4.append(j4)
        if self.k0 <= k < self.k1:
            self._buf_lag.append(lag); self._buf_j4.append(j4)
        elif k >= self.k1 and self.lag0 is None:
            self.lag0 = float(np.median(self._buf_lag)) if self._buf_lag else 0.0
            self.j40 = float(np.median(self._buf_j4)) if self._buf_j4 else 0.0
        dl = lag - (self.lag0 if self.lag0 is not None else self.lag_start)
        dj4 = abs(j4 - (self.j40 if self.j40 is not None else self.j4_start))
        w = c.speed_window
        ratio = 1.0
        cruise = k >= w and bool(np.all(-self.path.v[k - w:k + 1] >= c.cruise_frac * c.speed))
        if cruise:
            vc = (self.path.h[k] - self.path.h[k - w]) * self.rate / w
            ratio = (hm - self.h_meas[k - w]) * self.rate / w / vc
        self.ratio.append(ratio)
        if dl * 1000 > c.cap_lag_mm or dj4 > c.cap_j4_deg:
            return self._stop("cap", k, hm)
        if (self.squash_below_h is not None and cruise and dl * 1000 >= c.squash_mm and hm < self.squash_below_h
                and c.band_lo_mm <= hm * 1000 <= c.squash_max_mm):
            return self._stop("squash", k, hm)   # the tarp pushes back: pinch here (S6c-5)
        if cruise and ratio < c.speed_ratio:
            self.run += 1
            self.max_run = max(self.max_run, self.run)
            if self.run == 1:
                self.h_first, self.p_first = hm, None if self._p is None else self._p.copy()
            if self.run >= c.hold_ticks:
                self.p_touch = self.p_first
                return self._stop(self._classify(self.h_first), k, self.h_first)
        else:
            self.run = 0
        return None

    def _classify(self, h: float) -> str:
        if h * 1000 > self.cfg.band_hi_mm:
            return "high"
        if h * 1000 < self.cfg.band_lo_mm:
            return "low"
        return "touch"

    def _stop(self, kind: str, k: int, h: float) -> str:
        self.kind, self.k_stop, self.h_touch = kind, k, h
        return kind

    def finish(self) -> str:
        """The path ended without a stop: "no_table" (the lag left at the end is friction, not a touch: 12-10 17:50).
        With squash allowed (a heaped tarp, nothing under it): fingertips measured on the touched table (within
        end_table_mm) and still pushed back (end_table_dl_mm) → "squash" there: the tarp was pressed to the table."""
        if self.kind is None:
            k = len(self.lag) - 1
            c = self.cfg
            if self.squash_below_h is not None and k >= 0:
                hm = self.h_meas[-1]
                dl = self.lag[-1] - (self.lag0 if self.lag0 is not None else self.lag_start)
                if c.band_lo_mm <= hm * 1000 <= c.end_table_mm and dl * 1000 >= c.end_table_dl_mm:
                    self.end_table = True
                    return self._stop("squash", k, hm)
            self.kind, self.k_stop = "no_table", k
        return self.kind

    def log(self) -> dict:
        m = len(self.lag)
        return {"t": np.arange(m) / self.rate, "h_cmd": self.path.h[:m], "h_meas": np.array(self.h_meas),
                "lag_mm": (np.array(self.lag) - (self.lag0 or 0.0)) * 1000, "j4_deg": np.array(self.j4) - (self.j40 or 0.0),
                "ratio": np.array(self.ratio), "lag0_mm": (self.lag0 or 0.0) * 1000, "kind": self.kind,
                "h_touch": self.h_touch, "k_stop": self.k_stop,
                "p_touch": None if self.p_touch is None else self.p_touch.tolist()}


def replay(log: dict, cfg: TouchConfig, rate: float = RATE_HZ, squash_below_h: float | None = None) -> TouchMonitor:
    """Run the touch rule `cfg` over a saved descent (touch_<k>.npz of grasp/tools/touch_test.py: h_cmd, h_meas,
    j4_deg) and return the monitor (.kind: the stop, or "no_table"; .max_run: the longest stall streak)."""
    h_cmd = np.asarray(log["h_cmd"], float)
    h_meas = np.asarray(log["h_meas"], float)
    j4 = np.asarray(log["j4_deg"], float)  # only differences are used: any offset is fine
    path = Path(Q=np.zeros((len(h_cmd), 7)), h=h_cmd, v=np.gradient(h_cmd) * rate if len(h_cmd) > 1 else np.zeros(1),
                T0=np.eye(4))
    m = TouchMonitor(None, path, np.array([0.0, 0.0, 1.0]), 0.0, cfg, rate, squash_below_h=squash_below_h)
    for k in range(len(h_cmd)):
        if m.update_h(k, float(h_meas[k]), float(j4[k])):
            break
    else:
        m.finish()
    return m


def max_stall_run(logs, cfg: TouchConfig) -> int:
    """The longest stall streak [ticks] over free-air descents `logs` (the rule never stopping): the touch rule's
    margin is hold_ticks minus this."""
    from dataclasses import replace
    c = replace(cfg, hold_ticks=10 ** 9, cap_lag_mm=1e9, cap_j4_deg=1e9)
    return max((replay(lg, c).max_run for lg in logs), default=0)


# -- the skill -----------------------------------------------------------------------------------------------
@dataclass
class TouchResult:
    kind: str                     # touch | squash | high | low | cap | no_table
    h_touch: float | None         # measured lowest-corner height above the table at the touch [m]
    pressed: bool                 # the press was set (kind == "touch" and press requested)
    log: dict


def shifted_q(ik, q_seed, T: np.ndarray, dz: float):
    """Joints for flange pose T moved dz along base +z (IK seeded at q_seed), or None."""
    import pinocchio as pin
    T2 = T.copy()
    T2[2, 3] += dz
    q, ok, _, _ = ik.solve(pin.SE3(T2[:3, :3].copy(), T2[:3, 3].copy()), q_seed, max_iter=200)
    return q if ok and ik.within_limits(q) else None


def retreat(arm, ik, mm: float, dps: float = 10.0, label: str = "touch: retreat") -> None:
    """Back straight up `mm` from where the fingertips are now (measured pose)."""
    q = arm.q()
    qr = shifted_q(ik, q, ik.fk_T(q), mm / 1000)
    if qr is None:
        arm.log(f"{label}: no IK {mm:.0f} mm up; holding")
        arm.hold()
        return
    arm.move_to(qr, dps, label=label)


def touch_down(arm, ik, n, d, cfg: TouchConfig, *, h_end: float | None = None, press: bool = True,
               press_dps: float = 3.0, label: str = "touch", squash_below_h: float | None = None) -> TouchResult:
    """From the current pose (fingertips above the target spot, about start_above_mm up), go straight down at
    cfg.speed until the monitor stops it, then press (touch) or retreat (anything else). h_end: where the path ends
    [m above the table]; default −backstop_mm, so that a table at or a little under 0 is met while the command still
    descends at cruise speed (a stall near the end of the path is not trusted).
    Raises ValueError before moving if the path can't be followed or would pass the backstop."""
    h_end = -cfg.backstop_mm / 1000 if h_end is None else h_end
    if h_end < -cfg.backstop_mm / 1000 - 1e-9:
        raise ValueError(f"path end {h_end * 1000:.0f} mm is below the backstop (table − {cfg.backstop_mm:.0f} mm)")
    why = check_gains(cfg, arm.gains())
    if why:
        raise ValueError(why)
    # from the last command (what was planned), not the measured pose: that one carries the PD lag and noise and can sit
    # a hair past a joint limit (straight-down poses often have J5 at its 0 deg stop)
    q0 = arm._q_cmd if arm._q_cmd is not None else arm.q()
    path = descend_path(ik, q0, n, d, h_end, cfg.speed, cfg.ramp_s)
    mon = TouchMonitor(ik, path, n, d, cfg, squash_below_h=squash_below_h)
    k, why = arm.stream(path.Q, label=f"{label}: down", on_tick=lambda k, o: mon.update(k, o["q"]))
    kind = why or mon.finish()
    log = mon.log()
    if kind == "squash":   # hold where the tarp pushed back (not the command 11 mm deeper); no press: it presses already
        arm.hold()
        arm.log(f"{label}: the tarp pushes back at {mon.h_touch * 1000:+.1f} mm (lag "
                f"{(mon.lag[-1] - (mon.lag0 or 0.0)) * 1000:.1f} mm) after {k / RATE_HZ:.2f} s"
                + (" (end of the path: the tarp pressed onto the table)" if mon.end_table else "") + ": pinch here")
        log["end_table"] = bool(mon.end_table)
        return TouchResult(kind, mon.h_touch, False, log)
    if kind == "touch":
        arm.log(f"{label}: table found {mon.h_touch * 1000:+.1f} mm from the plane after {k / RATE_HZ:.2f} s")
        if not press:
            return TouchResult(kind, mon.h_touch, False, log)
        # the press: the lowest corner press_mm under the touch height, never past the backstop, from the command
        h_target = max(mon.h_touch - cfg.press_mm / 1000, -cfg.backstop_mm / 1000)
        q_now = arm._q_cmd if arm._q_cmd is not None else arm.q()
        T_now = ik.fk_T(q_now)
        dz = (h_target - lowest_height(T_now, n, d)) / max(float(n[2]), 1e-6)
        qp = shifted_q(ik, q_now, T_now, dz)
        if qp is None:
            retreat(arm, ik, cfg.retreat_mm)
            return TouchResult("no_press_ik", mon.h_touch, False, log)
        arm.move_to(qp, press_dps, label=f"{label}: press", from_cmd=True, settle_s=0.2, min_time_s=0.3)
        log["h_press_cmd"] = h_target
        return TouchResult(kind, mon.h_touch, True, log)
    arm.log(f"{label}: {kind}" + (f" at {mon.h_touch * 1000:+.1f} mm" if mon.h_touch is not None else ""))
    if kind == "cap":
        arm.hold()
    retreat(arm, ik, cfg.retreat_mm)
    return TouchResult(kind, mon.h_touch, False, log)
