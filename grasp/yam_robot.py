"""Thin wrapper around i2rt's YAM robot for the grasp executor. **Moves the arm.**

- connect(): i2rt get_yam_robot(channel, YAM, LINEAR_4310). With zero_gravity_mode=False the arm holds the pose it
  is in when the motors start (it does not jump). The linear_4310 gripper auto-calibrates its limits on connect
  (it opens and closes once) unless GRASP_GRIPPER_LIMITS="closed,open" (motor rad) is given.
- move_to(): smooth (minimum-jerk) joint interpolation at 100 Hz with a joint-speed cap, a STOP file and a tracking
  check: if any joint lags its command by more than `track_tol_deg` the motion stops and the arm holds where it is.
- stream(): send a precomputed path one row per tick (constant speed, e.g. the touch-down in grasp/contact.py) with
  the same STOP file / tracking checks and a per-tick callback that may stop it.
- every command logs the measured joints, velocities, motor efforts (i2rt get_observations) and the feedforward torque
  i2rt sent (get_motor_torques: gravity + friction compensation, not a measurement) → commands.npz.
- close(): i2rt drops the torque on close, so the arm falls unless it is resting. Callers go to the rest pose first.

Velocity feedforward (i2rt command_joint_state) is deliberately not used: in i2rt v1.4.9 it replaces the command with
an all-zero one (kp = kd = 0) *outside* the command lock before filling it in, so the control thread can pick up one
zero-gain tick. At constant speed the PD drag lag is constant and grasp/contact.py subtracts it as a baseline.

i2rt state vector = 6 arm joints [rad] + gripper (normalised, 1 = open, 0 = closed).
"""
from __future__ import annotations

import os
import time

import numpy as np

from grasp.arm import N_DOF

STOP_FILE = os.path.expanduser(os.environ.get("GRASP_STOP_FILE", "~/grasp_runs/STOP"))
RATE_HZ = 100.0


def ensure_can_up(channel: str, bitrate: int = 1000000) -> None:
    """A USB-CAN adapter that re-enumerates (cable / USB replug) comes back DOWN, and i2rt then reports the first motor
    as unreadable (2026-12-02). Bring it up (needs passwordless sudo, as on the Orin) or say clearly what to run."""
    import subprocess
    p = f"/sys/class/net/{channel}/operstate"
    if not os.path.exists(p):
        raise RuntimeError(f"CAN interface {channel} does not exist (adapter unplugged / renamed?): ip -br link | grep can")
    if open(p).read().strip() in ("up", "unknown"):
        return
    cmd = ["sudo", "-n", "ip", "link", "set", channel, "up", "type", "can", "bitrate", str(bitrate)]
    if subprocess.run(cmd, capture_output=True).returncode != 0 or open(p).read().strip() not in ("up", "unknown"):
        raise RuntimeError(f"CAN interface {channel} is DOWN: sudo ip link set {channel} up type can bitrate {bitrate}")
    print(f"[yam] {channel} was down: brought it up at {bitrate} bit/s", flush=True)


def gripper_model_mass(gripper_type) -> float:
    """Mass of the gripper's root body in i2rt's MJCF (linear_4310: 0.553219 kg)."""
    import xml.etree.ElementTree as ET
    root = ET.parse(gripper_type.get_xml_path()).getroot()
    body = next(b for b in root.iter("body") if b.get("name") == "gripper")
    return float(body.find("inertial").get("mass"))


class MotionAborted(RuntimeError):
    pass


def min_jerk(s: np.ndarray) -> np.ndarray:
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


class YamArm:
    def __init__(self, robot, verbose: bool = True, sim: bool = False):
        self.robot = robot
        self.verbose = verbose
        self.sim = sim
        self.realtime = True  # False: skip the per-tick sleeps (tests with a fake robot)
        self._label = "idle"
        # command log: (t, label, q_cmd[6], g_cmd, q_meas[6], g_meas, qd_meas[6], eff[6], g_vel, g_eff, tau_ff[6])
        self._rows = []
        self._mcap = None
        self._gripper_cmd = float(self.state()[N_DOF]) if len(self.state()) > N_DOF else 1.0
        self._q_cmd = None  # last commanded arm joints [rad]

    @classmethod
    def connect(cls, channel: str | None = None, sim: bool = False, gravity_comp: bool = False) -> "YamArm":
        from i2rt.robots.get_robot import get_yam_robot
        from i2rt.robots.utils import ArmType, GripperType

        channel = channel or os.environ.get("GRASP_CAN_CHANNEL", "can0")
        if not sim:
            ensure_can_up(channel)
        kw = {}
        extra = float(os.environ.get("GRASP_EE_EXTRA_MASS", "0") or 0)
        if extra:
            # i2rt's ee_mass REPLACES the gripper body's mass in the MuJoCo model used for gravity compensation,
            # so pass gripper + extra (wrist camera, mount). The extra mass is put at the gripper's own COM.
            kw["ee_mass"] = gripper_model_mass(GripperType.LINEAR_4310) + extra
        lim = os.environ.get("GRASP_GRIPPER_LIMITS")
        if lim:
            kw["gripper_limits_override"] = np.array([float(v) for v in lim.split(",")])
        tries = 1 if sim else int(os.environ.get("GRASP_CONNECT_TRIES", "3"))
        for k in range(tries):
            try:
                robot = get_yam_robot(channel=channel, arm_type=ArmType.YAM, gripper_type=GripperType.LINEAR_4310,
                                      zero_gravity_mode=gravity_comp, sim=sim, **kw)
                break
            except (AssertionError, RuntimeError) as e:
                # 2026-12-02: one start-up failed with "fail to communicate with the motor 6" although every motor
                # answered a ping right after. i2rt fails before enabling the arm, so retrying is safe.
                if k == tries - 1:
                    raise
                print(f"[yam] start-up failed ({str(e).splitlines()[0][:100]}): retry {k + 2}/{tries} in 2 s", flush=True)
                time.sleep(2.0)
        arm = cls(robot, sim=sim)
        g = arm.gripper()
        if not sim and np.isfinite(g) and not (-0.1 <= g <= 1.1):
            robot.close()
            raise RuntimeError(f"gripper reads {g:.2f} (should be 0..1): its limits do not match the motor's frame, and "
                               "commanding it would stall it against its end stop and overheat it. Unset GRASP_GRIPPER_LIMITS "
                               "so i2rt calibrates it")
        try:
            lim = robot.get_robot_info().get("gripper_limits")
            if lim is not None and not os.environ.get("GRASP_GRIPPER_LIMITS"):
                arm.log(f"gripper limits {np.round(lim, 4).tolist()} (set GRASP_GRIPPER_LIMITS=\"{lim[0]:.4f},{lim[1]:.4f}\" "
                        "to skip the calibration next time)")
        except Exception:  # noqa: BLE001  info only
            pass
        if extra:
            arm.log(f"gravity comp: end-effector mass {kw['ee_mass']:.3f} kg (gripper + {extra:.3f} kg GRASP_EE_EXTRA_MASS)")
        arm.log(f"connected on {channel}{' (sim)' if sim else ''}; q = {np.round(np.rad2deg(arm.q()), 1).tolist()} deg, "
                f"gripper {arm.gripper():.2f}")
        return arm

    # -- state ------------------------------------------------------------------------------------------
    def log(self, msg: str) -> None:
        if self.verbose:
            print(f"[yam] {msg}", flush=True)

    def state(self) -> np.ndarray:
        return np.asarray(self.robot.get_joint_pos(), float)

    def q(self) -> np.ndarray:
        """6 arm joints [rad]."""
        return self.state()[:N_DOF].copy()

    def gripper(self) -> float:
        s = self.state()
        return float(s[N_DOF]) if len(s) > N_DOF else float("nan")

    def observe(self) -> dict:
        """Everything i2rt measures, copied: q, qd [rad, rad/s], eff [Nm, from motor current], gripper g / g_vel / g_eff,
        and tau_ff = the feedforward torque i2rt last sent (gravity + friction compensation). NaN where unavailable."""
        t = time.time()
        nan6 = np.full(N_DOF, np.nan)
        get = getattr(self.robot, "get_observations", None)
        if get is None:
            s = self.state()
            o = {"t": t, "q": s[:N_DOF].copy(), "g": float(s[N_DOF]) if len(s) > N_DOF else np.nan, "qd": nan6.copy(),
                 "eff": nan6.copy(), "g_vel": np.nan, "g_eff": np.nan}
        else:
            r = get()
            o = {"t": t, "q": np.array(r["joint_pos"], float)[:N_DOF], "qd": np.array(r["joint_vel"], float)[:N_DOF],
                 "eff": np.array(r["joint_eff"], float)[:N_DOF],
                 "g": float(np.ravel(r["gripper_pos"])[0]) if "gripper_pos" in r else np.nan,
                 "g_vel": float(np.ravel(r["gripper_vel"])[0]) if "gripper_vel" in r else np.nan,
                 "g_eff": float(np.ravel(r["gripper_eff"])[0]) if "gripper_eff" in r else np.nan}
        tau = getattr(self.robot, "get_motor_torques", lambda: None)()
        o["tau_ff"] = nan6.copy() if tau is None else np.array(tau, float)[:N_DOF]
        return o

    def gains(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The PD gains i2rt runs the joints with (kp, kd incl. the gripper), or None (simulator / unknown)."""
        try:
            info = self.robot.get_robot_info()
        except Exception:  # noqa: BLE001
            return None
        if info.get("sim") or "kp" not in info or "kd" not in info:
            return None
        return np.array(info["kp"], float), np.array(info["kd"], float)

    def alive(self) -> bool:
        """Is i2rt's control loop still running? It exits when a motor drops off the bus (2026-12-02: motor 6
        'loss communication'); after that nothing holds the arm and the joint state is frozen."""
        th = getattr(self.robot, "_server_thread", None)
        chain = getattr(self.robot, "motor_chain", None)
        return (th is None or th.is_alive()) and (chain is None or getattr(chain, "running", True))

    def _command(self, q: np.ndarray, g: float) -> dict:
        """Send one position command; returns (and logs) what the arm measured right after it."""
        if not self.alive():
            raise MotionAborted("i2rt's control loop has stopped (a motor lost communication): the arm is NOT held — "
                                "support it and check the motor wiring")
        q = np.asarray(q, float).copy()
        self.robot.command_joint_pos(np.r_[q, g])
        self._q_cmd = q
        o = self.observe()
        self._rows.append((o["t"], self._label, q, float(g), o["q"], o["g"], o["qd"], o["eff"], o["g_vel"], o["g_eff"],
                           o["tau_ff"]))
        return o

    # -- dataset logging ----------------------------------------------------------------------------------
    def save_commands(self, path: str) -> int:
        """Write the 100 Hz command log to an npz: commanded vs measured joints [rad] and gripper, plus the measured
        joint velocities, motor efforts [Nm], gripper velocity / effort and i2rt's feedforward torque."""
        if not self._rows:
            return 0
        t, lab, qc, gc, qm, gm, qd, eff, gv, ge, tff = zip(*self._rows)
        labels = sorted(set(lab))
        np.savez_compressed(path, t=np.array(t), q_cmd=np.array(qc), gripper_cmd=np.array(gc), q_meas=np.array(qm),
                            gripper_meas=np.array(gm), segment=np.array([labels.index(x) for x in lab], np.int16),
                            segment_names=np.array(labels), qd_meas=np.array(qd), eff_meas=np.array(eff),
                            gripper_vel=np.array(gv), gripper_eff=np.array(ge), tau_ff=np.array(tff))
        return len(t)

    def start_mcap(self) -> None:
        """i2rt: every motor feedback frame (position, velocity, effort, torques, temperatures) to an MCAP file."""
        try:
            self._mcap = self.robot.start_mcap_recording()
        except Exception as e:  # noqa: BLE001  never stop a run for logging
            self.log(f"MCAP recording not started: {e}")

    def stop_mcap(self, dest_dir: str) -> str | None:
        if self._mcap is None:
            return None
        import shutil
        try:
            self.robot.stop_mcap_recording()
            dst = os.path.join(dest_dir, "robot.mcap")
            shutil.move(str(self._mcap), dst)
            return dst
        except Exception as e:  # noqa: BLE001
            self.log(f"MCAP recording not saved: {e}")
            return None

    # -- motion -----------------------------------------------------------------------------------------
    def move_to(self, q_target, dps: float, *, label: str = "", track_tol_deg: float = 12.0,
                settle_s: float = 0.3, min_time_s: float = 0.5, from_cmd: bool = False) -> None:
        """Joint-space minimum-jerk move to q_target [rad] with the fastest joint at <= dps [deg/s] peak (approx).
        from_cmd: start from the last commanded pose instead of the measured one (keeps a press on a surface: the
        measured pose of a pressed arm sits above its command, and starting there would release the press first)."""
        q0 = self._q_cmd.copy() if from_cmd and self._q_cmd is not None else self.q()
        q1 = np.asarray(q_target, float)
        span = np.max(np.abs(np.rad2deg(q1 - q0)))
        # minimum-jerk peak speed = 1.875 * span / T
        T = max(min_time_s, 1.875 * span / max(dps, 1e-3))
        n = max(2, int(T * RATE_HZ))
        self._label = label or "move"
        self.log(f"{label or 'move'}: {span:.1f} deg max joint change in {T:.1f} s")
        t0 = time.time()
        for k, s in enumerate(min_jerk(np.linspace(0, 1, n))):
            if os.path.exists(STOP_FILE):
                self.hold()
                raise MotionAborted(f"STOP file {STOP_FILE} during {label}")
            qc = q0 + (q1 - q0) * s
            o = self._command(qc, self._gripper_cmd)
            lag = np.max(np.abs(np.rad2deg(o["q"] - qc)))
            if lag > track_tol_deg:
                self.hold()
                raise MotionAborted(f"tracking error {lag:.1f} deg > {track_tol_deg} during {label} (collision or blocked?)")
            dt = t0 + (k + 1) / RATE_HZ - time.time()
            if dt > 0 and self.realtime:
                time.sleep(dt)
        if self.realtime:
            time.sleep(settle_s)
        err = np.max(np.abs(np.rad2deg(self.q() - q1)))
        self.log(f"{label or 'move'}: done, final error {err:.1f} deg")

    def stream(self, Q, *, label: str = "stream", on_tick=None, track_tol_deg: float = 12.0) -> tuple[int, str | None]:
        """Send a precomputed joint path Q (N, 6) [rad], one row per 1/RATE_HZ tick (the caller samples it at that
        rate, e.g. a constant-speed descent). After each command on_tick(k, obs) may return a reason (str) to stop
        there; the arm then keeps the last command (the caller decides what comes next). Returns (last k, reason or
        None). The STOP file and the tracking check abort as in move_to."""
        Q = np.asarray(Q, float)
        self._label = label
        self.log(f"{label}: {len(Q)} ticks ({len(Q) / RATE_HZ:.1f} s)")
        t0 = time.time()
        for k, qc in enumerate(Q):
            if os.path.exists(STOP_FILE):
                self.hold()
                raise MotionAborted(f"STOP file {STOP_FILE} during {label}")
            o = self._command(qc, self._gripper_cmd)
            lag = np.max(np.abs(np.rad2deg(o["q"] - qc)))
            if lag > track_tol_deg:
                self.hold()
                raise MotionAborted(f"tracking error {lag:.1f} deg > {track_tol_deg} during {label} (collision or blocked?)")
            if on_tick is not None:
                why = on_tick(k, o)
                if why:
                    self.log(f"{label}: stopped at tick {k} ({k / RATE_HZ:.2f} s): {why}")
                    return k, why
            dt = t0 + (k + 1) / RATE_HZ - time.time()
            if dt > 0 and self.realtime:
                time.sleep(dt)
        return len(Q) - 1, None

    def set_gripper(self, g: float, duration_s: float = 0.8, label: str = "", hold: str = "meas") -> float:
        """Command the gripper (normalised, 1 = open) while holding the arm; returns the measured position after.
        hold="meas" holds the measured pose (as before); hold="cmd" keeps the last arm command, so a press made just
        before (touch-down) is kept while the jaws close."""
        qh = self._q_cmd.copy() if hold == "cmd" and self._q_cmd is not None else self.q()
        self._label = f"gripper {label}".strip()
        g0 = self._gripper_cmd
        n = max(2, int(duration_s * RATE_HZ))
        for s in np.linspace(0, 1, n):
            self._gripper_cmd = g0 + (g - g0) * s
            self._command(qh, self._gripper_cmd)
            if self.realtime:
                time.sleep(1.0 / RATE_HZ)
        if self.realtime:
            time.sleep(0.4)
        pos = self.gripper()
        self.log(f"gripper {label}: cmd {g:.2f}, now {pos:.3f}")
        return pos

    def hold(self) -> None:
        """Hold the current pose (no-op when i2rt's control loop is gone)."""
        if self.alive():
            self._command(self.q(), self._gripper_cmd)

    def gravity_comp(self) -> None:
        """Let the arm be moved by hand (i2rt gravity compensation)."""
        self.robot.enter_gravity_comp_idle()

    def close(self) -> None:
        """Release the motors (the arm drops unless it is resting!)."""
        self.robot.close()
