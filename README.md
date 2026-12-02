# YAM grasping and recognition

The tabletop sorter from `openarm_graspgen_recog` (OpenArm), ported to **one I2RT YAM arm** (6-DOF, stock
`linear_4310` gripper) with a **fixed RealSense D435i on a stand** above the table.

capture → YOLOE-26 masks → rule-based target (isolated objects first, farthest first; else top of the heap)
→ SigLIP2 material (metal / wood / composite) → GraspGenX grasps → YAM IK → pick → place by material → repeat
until nothing pickable is left.

The OpenArm code is kept for reference in `legacy_openarm/` (not used by anything here).

## What changed from the OpenArm version

| | OpenArm (`legacy_openarm/`) | YAM (here) |
|---|---|---|
| Arm | 2 × 7-DOF, lerobot (degrees), mirrored left/right, choose arm by material | 1 × 6-DOF, i2rt (radians; plan.json in degrees) |
| Robot model / IK | `openarm_v10_bimanual.urdf`, `ik/openarm_*_ik.py` | `urdf/yam/yam.urdf` (from i2rt + a `tcp` frame), `ik/yam_ik.py` |
| Gripper | custom fin-ray, 110 mm, flange→tip 140 mm | stock linear_4310, ~94 mm, flange→tip 146.8 mm (`grasp/config/yam_gripper.json`, `yam_sweep.json`) |
| Grasp frame | GraspGenX → link7 needed a taught transform | GraspGenX frame == YAM flange frame (no transform) |
| Camera | chest camera, on Thor over ssh | fixed camera on this machine (`grasp/capture.py`) |
| Hand-eye | ArUco on the wrist + joint sweeps | ArUco on the gripper, arm moved by hand in gravity comp (`grasp/handeye.py`) |
| Collision | cuRobo servers (2 GPUs' worth) | table + keep-out boxes + jaw-vs-neighbour check (no cuRobo) |
| Placing | offset from the object (`ROUTE_OFFSET`) | fixed bins per material (`GRASP_BINS`), offsets as a fallback |
| Executor | `run_grasp.py` (1100 lines, wrist servo, CAN details) | `grasp/run_grasp.py` (min-jerk moves, tracking check, STOP file, empty-grasp check, safe release) |

Unchanged: `segment.py`, `classification.py`, `objects.py`, `depth.py` (now reads the YAM jaw size), `infer.py`,
the YOLOE target rule in `grasp/tools/snap.py` (was `thor_snap.py`).

## Layout

| Path | What |
|---|---|
| `grasp/capture.py` | RealSense capture (colour, depth, intrinsics) |
| `grasp/tools/snap.py` | capture or reload → `--yoloe`: masks, target rule, material → `object.npy`, `pick.json`, `object_alt_*.npy` |
| `grasp/segment.py`, `grasp/classification.py` | YOLOE-26 (`yoloe-26l-seg-pf.pt`), SigLIP2 zero-shot material |
| `grasp/plan.py` | GraspGenX → filters → IK for above / pregrasp / grasp / lift → `plan.json` (**no motion**) |
| `grasp/tools/plan_place.py` | carry / place poses for the material's bin → `plan.json` (**no motion**) |
| `grasp/run_grasp.py` | executes `plan.json`; dry run unless `--go`; `--sim` runs i2rt's MuJoCo SimRobot |
| `grasp/tools/run_pipeline.sh` | the whole loop |
| `grasp/handeye.py` | `collect` (gravity comp, move by hand) and `fit` → `T_base_cam.json` |
| `grasp/tools/move_to.py` | `--read`, `--teach` (live joint angles + TCP while you move the arm), go to a pose / rest |
| `grasp/yam_robot.py`, `grasp/arm.py`, `grasp/gripper.py` | i2rt wrapper, joint / site settings, gripper dimensions |
| `grasp/config/sites/yam-lab.env` | site values (rest pose, bins, keep-out boxes, speeds …) |
| `tests/` | `PYTHONPATH=. python -m unittest discover -s tests` (no robot / camera needed) |

## Install (x86 PC)

```bash
git clone https://github.com/i2rt-robotics/i2rt ~/work/i2rt
python3.11 -m venv .venv
.venv/bin/pip install -e ~/work/i2rt
.venv/bin/pip install -r requirements.txt
# GraspGenX server (own env, GPU):
git clone https://github.com/NVlabs/GraspGenX ~/work/GraspGenX && cd ~/work/GraspGenX
uv venv --python 3.11 && uv pip install --prerelease=allow -e ".[serve]" open3d opencv-python-headless
.venv/bin/python client-server/graspgenx_server.py --config ext/graspgenx_checkpoints/release \
    --assets_dir ext/gripper_descriptions/gripper_descriptions/assets --port 5556
```
`grasp/infer.py` has its own minimal ZMQ client for the server, so the GraspGenX package is not needed in this env.

If ROS is sourced, `LD_LIBRARY_PATH` contains `/opt/ros/...` and pinocchio fails with
`libboost_python38 ... undefined symbol`. `run_pipeline.sh` strips it; for single scripts use `LD_LIBRARY_PATH= python ...`.

## On the Jetson AGX Orin (`orboh-jetson-agx-orin`, set up 2026-12-02)

JetPack 7 (L4T R39.2), Ubuntu 24.04, CUDA 13.2, Python 3.12, 64 GB. Repo at `~/projects/YAM_grasping_and_recog`.

- **Env** `.venv` is small and reuses the Orin's existing builds instead of reinstalling them (disk is tight):
  - `zz_recog_venv.pth` adds `~/work/recog/.venv` (CUDA torch 2.9.1, ultralytics, transformers, pinocchio, open3d)
  - `zz_pyrealsense2.pth` adds `~/projects/librealsense/build/Release` (pyrealsense2 built from source)
  - own packages: i2rt (`pip install --no-deps -e ~/work/i2rt`) + its runtime deps (mujoco, python-can, dm-env,
    mcap-ros2-support, …) with numpy kept at recog's 1.26.4 (i2rt's 2.2.6 pin is only for its own OpenCV wheel)
- **GraspGenX server**: `~/work/GraspGenX` (its own venv), port 5556. Start:
  `cd ~/work/GraspGenX && setsid nohup .venv/bin/python client-server/graspgenx_server.py --config ext/graspgenx_checkpoints/release --assets_dir ext/gripper_descriptions/gripper_descriptions/assets --port 5556 > ~/grasp_runs/logs/server_graspgenx.log 2>&1 &`
  (~15 s to load). `grasp/infer.py` talks to it with a built-in ZMQ client, so the GraspGenX package is not needed on PYTHONPATH.
- Measured: GraspGenX 600 grasps in 2.0 s; plan.py incl. IK 5.7 s; tests 22/22.
- Hardware: the YAM's USB-CAN adapter and the RealSense must be plugged into the Orin. Its own `can0`/`can1` are
  the SoC's CAN controllers (need an external transceiver); the candleLight USB adapter shows up as another `canN`.
- **After every boot: `sudo jetson_clocks`** (locks the CPU at 2.2 GHz). Without it i2rt's control loop ran at ~90 Hz
  and stalled under load until the motors' communication watchdog tripped ('loss communication'); with it 259 Hz.
- After a USB replug the CAN adapter comes back DOWN; grasp/yam_robot.py brings it up (passwordless sudo on the Orin).
- From the PC: USB link `orin-usb` (NetworkManager, DHCP from the Orin) → `ssh orboh@192.168.55.1`.

## Bring-up (in this order; the arm moves only in steps 4, 5 and 7)

1. `sudo ip link set can0 up type can bitrate 1000000`; `python grasp/tools/move_to.py --read` reads the joints.
   The gripper calibrates on connect (it opens and closes once); copy the printed `GRASP_GRIPPER_LIMITS` into the site env.
2. Camera: `python grasp/capture.py --out grasp/runs/cap_test` and check `color.png`.
3. Check that the rest pose (`GRASP_REST`, default all zeros = folded) is one where the arm rests unpowered:
   the executor releases the motors there.
4. Hand-eye: the gripper already carries a 2×2 ArUco board (DICT_4X4_50, ids 20–23).
   `python grasp/handeye.py collect --marker-id 20` (gravity comp: move the arm by hand through ~25 poses over the
   table, pausing at each), then `python grasp/handeye.py fit grasp/runs/handeye_<ts> --marker-id 20 --install`.
   Aim for RMS < 5 mm.
5. `python grasp/tools/move_to.py --teach`: find `GRASP_PREFER` (a typical reach-down pose), the bin positions
   (`GRASP_BINS`, the printed TCP x,y) and the keep-out box for the camera stand (`GRASP_KEEPOUT_BOXES`). Write them
   in `grasp/config/sites/yam-lab.env`. Measure the open jaw gap → `GRASP_GRIPPER_OPEN_WIDTH`.
6. Dry runs: `bash grasp/tools/run_pipeline.sh --live` (captures, plans, checks; no motion). Look at
   `grasp/runs/<cap>/overlay.jpg` and `plan.png`. `python grasp/run_grasp.py grasp/runs/<cap> --sim` replays it in MuJoCo.
7. Real run, with a person at the robot and the e-stop in hand: `bash grasp/tools/run_pipeline.sh --live --go --n 1`,
   then without `--n`. Stop: Ctrl-C or `touch ~/grasp_runs/STOP`.

## Safety behaviour of the executor

- Every segment is checked before anything moves: joint limits, arm height above the table, keep-out boxes.
- A joint lagging its command by > 12° (collision / blocked) stops the motion and the arm holds.
- An empty grasp (gripper closes fully) is reported as missed; the arm goes back to rest without placing.
- i2rt drops the torque when it closes, so the motors are released only at the rest pose. Anywhere else the arm
  switches to gravity compensation and waits for you to guide it to rest and press Enter.

## Verified so far (2026-12-02, on the laptop, no arm motion)

- `tests/`: 22 tests pass, including YAM FK against i2rt's own MuJoCo model, IK, and a synthetic
  plan → bin placement → execution run on i2rt's SimRobot.
- Camera capture on the real D435i, YOLOE-26 + SigLIP2 + target rule on that frame (CPU: YOLOE 2.5 s, SigLIP2 2 s per crop).
- Not yet: hand-eye, GraspGenX on real objects, any real arm motion.

## To tune on the real setup

- Gripper numbers are from i2rt's CAD (`grasp/config/yam_gripper.json`); measure the real opening and fingertip length.
- `GRASP_EMPTY_BELOW` (empty-grasp threshold) depends on the gripper calibration; check with a thin object.
- Material prompts (`grasp/classification.py`): add prompts for the objects you actually sort. A crumpled clear
  plastic bag first came out as "metal 0.50": the model matched the plastic-bag prompt best, but class scores were
  the *mean* over prompts. Now logsumexp (composite 0.97 on that crop); `GRASP_SIGLIP_POOL=mean` restores the
  OpenArm rule. Re-check a thin aluminium bar, the case the mean was introduced for.
- Transparent objects (that bag) give poor RealSense depth, so their points and grasps are unreliable.
