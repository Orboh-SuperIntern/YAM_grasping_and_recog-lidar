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

## Blue sheet: pull it out of the white tape frame (2026-12-04〜07)

Task (Kota, 12-04): grab the blue sheet anywhere and pull it from inside the white tape frame to outside.

| Path | What |
|---|---|
| `grasp/sheet_seg.py` | sheet / not-sheet per pixel (LR-ASPP MobileNetV3, ~25–30 ms on the Orin) |
| `grasp/sheet_frame.py`, `grasp/config/sheet_frame.json` | the tape frame in the stand image; **outside = no sheet pixel on / inside the tape**; pull side and the way out on the table |
| `grasp/tools/sheet_snap.py` | fold to grab (trailing edge, skipping failed spots) → `object.npy`, `pick.json`, `GRASP`, `PULL`, `DROP` |
| `grasp/tools/sheet_loop.py` | **the task**: capture → outside? → snap → plan → place → dry check → move, repeated (below) |
| `grasp/tools/sheet_record.py`, `sheet_prelabel.py`, `sheet_tapefix.py`, `sheet_seg_train.py`, `sheet_seg_view.py` | data: record → SAM 3 masks → remove the tape → train → view |
| `grasp/sheet_cls.py`, `grasp/tools/sheet_collect/train/check.py` | an outside / not_outside image classifier: code only, never trained on real images (`sheet_loop --cls-model` would use it) |

```bash
python grasp/tools/sheet_loop.py            # dry: one round of capture → plan → checks, no motion
python grasp/tools/sheet_loop.py --go       # MOVES the arm (person at the robot, e-stop in hand)
```

Retry policy of `sheet_loop.py`: every round starts from a new picture with the arm at rest. The last grasp is judged
by the camera (the sheet mask around its grasp point unchanged and no less sheet in the frame = missed), not by the
gripper (on thin film it reads ~0 even when holding). A missed spot is excluded; a plan / place / dry-check failure
also excludes the spot. Done when "outside" twice in a row. Stops after 3 failures in a row or 10 grasps (exit 1),
when a person is needed (no sheet seen / out of reach / no fold, exit 2), or on an arm error or STOP (exit 3, never
retried: the arm may be held away from rest). The pull side is chosen in the first round and kept.

Models (`grasp/runs/`, not in git, copy to each machine): `GRASP_SHEET_SEG` in the site env. If the stand camera is
moved: `python grasp/sheet_frame.py --setup <stand image with no sheet>` (needs the SAM 3 weights).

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
