# Moving the plastic tarp off the station by touch — architecture and how to reproduce it (2026-12-10)

作業者: Sun (from Claude Code on Kota's PC)

Branch `feat/lidar-sheet-grasp` of `Orboh/YAM_grasping_and_recog`, the commit after `6ceeb70` [37]. Numbers in
square brackets refer to the References at the end (repo files, commits, run folders on the Orin, measurements).

## 1. Summary

- **Idea (Sun, 12-10):** "as soon as it finds the resistance the end effector will not go that much inside and then
  the gripper will grip slowly and then try to clear the work station of the tarp". The arm comes straight down over
  the tarp slowly, feels the table under it, presses lightly, closes slowly, and checks the gripper reading to see
  whether the tarp is held [1][2][4].
- **Why:** the first real move (16:28) planned the pinch height from one picture and ran blind. It closed above the
  14.2 cm crest (fingertip centres at 15.0 / 14.6 cm; a 45° tilt along the jaw axis lifted one pad) and nothing told
  the arm it had missed [38].
- **Touch test S3 on the real arm (12-10):**
  - 4 of 4 bare-table touches were found; the touched table plane fits with an rms of 0.05 mm [40].
  - An 8 mm press read 520 g (5.1 N) on a kitchen scale [41].
  - Straight down the fingertips are stiff: 0.77 N/mm [1][41].
  - 2 of 2 pinches of tarp lying flat held (gripper 0.0090 / 0.0092; empty 0.0041) [42][43].
  - 2 of 2 descents onto a wooden block under the tarp were refused as "high" and retreated [43].
- **S5 (no arm motion):** the touch grasp is built into the station loop [36][37]. Of the 11 saved 12-10 folds,
  9 plan and run the whole sequence on the fake arm (touch at the table, held, placed); 2 are out of straight-down
  reach [44].
- **S6a, first real touch grasp in the station loop (19:17):** the arm touched the table under a fold (+1.0 mm),
  pressed, pinched (gripper 0.0061, just over the 0.0055 line), lifted, carried and released in 38.7 s. The tarp
  moved a little, but the next picture judged "did not move", because the tarp fills the camera's whole view
  (§1.1) [46][47].
- **Next (Sun, 12-10):** the tarp is too long for one pull, so clear it by a **recursive pull**: bite, pull a
  length out, re-perceive, bite again, until no tarp is left inside the frame (§2.8, S6c).
- **Tests:** 140 tests pass on the Orin (2 skipped), plus 37 in the arm's venv [24].

## 1.1 Real run on the robot (S6a, 2026-12-10 19:17)

Command (the Orin, started over ssh at Sun's request, Sun at the robot):
`bash grasp/tools/station_touch.sh --tarp-only --flat-pinch --max-attempts 1 --go` [6][46].

**Fixes needed first (19:07–19:16).** Sun: "it didn't run". The dry check had passed, then the `--go` rounds found
no fold:

| Time | Symptom | Cause | Fix [8] |
|---|---|---|---|
| 19:07–19:08 | dry OK, `--go` "no fold" on the same scene | the fold measured 69 mm wide at a 70 mm limit; single depth frames flicker, so it passed and failed by turns (0 pixels had changed in the colour image) | station pictures take the median of 15 depth frames (`--frames`) |
| 19:11 | "no fold" with the median | only 19.6 % of pixels kept (79 % flickering: a bad depth period) | retake, up to 3 times, when fewer than 60 % of pixels are kept (`MIN_KEPT`, `MEDIAN_TRIES`) |
| 19:14 | "1 ridges, none with a grasp that passes" | the old jaw-clearance check of the non-touch planner flipped between 59 and 65 mm | with `--touch` the ridge tool keeps the folds `plan_touch` can do (`first_touchable`); `station_clear` passes `--touch` |

**The round (19:17:10)** [46][47]:

| Step (t from the start, s) | Result |
|---|---|
| picture | fold at (0.143, −0.177) m, 9.4 cm high, 58 mm wide at the fingertips; 95.8 % of depth pixels kept |
| start → above (1.3–6.3) | 119.8° in 5.0 s, tracking error ≤ 1.6° |
| touch: down (8.1–16.4) | watched descent from 70 mm; stall at **+1.0 mm** over the touched table after 8.3 s → "touch" |
| press (16.4–17.2) | 8 mm |
| pinch (17.4–20.3) | gripper **0.0061** > `hold_min` 0.0055 → "holding" (empty 0.0041, 1 layer 0.0070) |
| lift (21.0–24.2), carry (24.6–31.0) | the carry was shortened to 75 % of its length |
| release (31.4–32.3), back to rest (32.7–38.4) | done in 38.7 s; motors released at rest |
| recording | top camera 640 frames, wrist 892, 3397 command samples, `robot.mcap` |
| next picture (19:19) | judged **"the tarp did not move"** (local IoU 0.95 ≥ 0.90; sheet pixels in the frame 136,298 → 136,244) → failure 1 of 3; stopped at `--max-attempts 1` (exit 1) |

![key frames: top camera (rows 1, 3) and wrist camera (rows 2, 4) at the end of each step](img/s6a_keyframes_20261210_1917.jpg)

**What really happened** [47][48]:
- The pinch caught a small bite of tarp. The reading 0.0061 lies between empty (0.0041) and one layer (0.0070). The
  wrist camera has tarp filling half its view at the jaws after the pinch and through the lift. During the carry the
  top camera shows a fold dragged along behind the gripper.
- Sun saw the tarp move a little. The pictures agree: the colour changed by more than 60 in 136,892 tarp pixels
  (61 % of the mask; mean brightness 114.2 vs 113.7, so not a light change).
- **The judge was blind:** the tarp covers the camera's whole view (its mask touches all four image edges), so its
  outline cannot change. The whole-mask IoU was still 0.965 and the centroid moved 3 px. A judge on the mask's
  outline cannot see a pull inside a tarp that is larger than the view.

![before (19:17), after (19:19) and the per-pixel difference](img/s6a_before_after_20261210_1917.jpg)

**Lessons:**
1. Touch → press → slow pinch works on the real arm inside the station loop: the table was found under the tarp
   within 1 mm, and nothing hit hard.
2. One bite moves one fold. The tarp is much larger than one carry (about 30 cm), so the station stays covered after
   any single pull. This is why Sun asked for a recursive pull (§2.8).
3. The judge must look at the tarp's surface (colour and depth change near the bite), not at its outline.
4. A reading just over `hold_min` means a thin bite. It held during this carry, but a deeper press or a second close
   is worth trying before lifting (S6b).

## 2. Architecture

```
 ┌──────────────────────────────── one round (re-perceive every round: the tarp deforms) ─────────────────────────┐
 │                                                                                                                 │
 │  stand camera D435i (fixed, T_base_cam)   LiDAR RS-Airy (box at the table corner, PTP time, IMU gravity)        │
 │            │ colour + depth (no hole filling)          │ 1 s snapshot via lidar_server.sh (no ROS in the grasp code)
 │            └──────────────┬────────────────────────────┘                                                        │
 │                     capture folder  grasp/runs/cap_station_<ts>/                                    [8][13]      │
 │                           │                                                                                     │
 │            sheet segmenter (LR-ASPP MobileNetV3) → sheet_mask.png                                 [10]          │
 │            white tape frame → sheet pixels inside the frame (done when < --min-inside-px, 2 pictures)   [14][5] │
 │                           │                                                                                     │
 │            top-down grids: table plane, LiDAR pose checked against the camera, heights of the sheet,           │
 │            "foreign" points (cables, clutter), LiDAR hints (hollow / solid / higher)               [11][12][8]  │
 │                           │                                                                                     │
 │       ┌───────────────────┴─────────────────────┐                                                               │
 │   ridge picker: a fold the open jaws can     flat picker (--flat-pinch, touch only): tarp lying flat,          │
 │   straddle (pick.json, picker "ridge") [7]   only sheet under the fingers (pick.json, picker "flat")   [9]     │
 │       └───────────────────┬─────────────────────┘     none → stop, a person reshapes the tarp (exit 2)          │
 │                           │                                                                                     │
 │            touch plan: straight down over the spot, jaws across the fold, descent path checked     [2][3]       │
 │            place plan: carry and release out of the frame (pull side)                              [16]         │
 │            dry check: every segment vs table, joint limits, keep-out boxes; the descent path        [4]         │
 │                           │                                                                                     │
 │            run_grasp (ARM MOVES, recorded: exec/stand_color.mp4 = top camera, wrist, robot.mcap)    [4][19]     │
 │              rest → above → pre (fingertips ≥ 70 mm, body 30 mm above the crest)                                │
 │              → TOUCH: watched straight-down descent at 10 mm/s until the table under the tarp stalls the arm    │
 │                 (high / low / no_table / cap → retreat 30 mm → rest, exit 5)                          [1]       │
 │              → PRESS 8 mm (≈ 6 N) → PINCH: close over 2.5 s keeping the press                                   │
 │              → HOLD CHECK: gripper reading > 0.0055 = tarp held (else open → rest, exit 4)                       │
 │              → lift 10 cm → carry → release 1 cm above the table → rest                                         │
 │                           │                                                                                     │
 └───────────────────────────┴── the next picture judges the pull (sheet around the grasp unchanged = missed) [15] ─┘
```

Stop at any time: Ctrl-C (the arm holds) or `touch ~/grasp_runs/STOP` [17].

### 2.1 Capture

- **In:** the stand camera and a LiDAR snapshot from the snapshot server.
- **Out:** `color.png`, `depth.npy`, `intrinsics.json`, `lidar.npz` and `meta.json` in a new
  `grasp/runs/cap_station_<ts>/` (`sheet_ridge.py --capture-to`) [8][13].
- **Rule:** the camera depth is taken without hole filling, because hole filling paints table depth into the shadows.
  The LiDAR is optional: with `--lidar auto` the camera alone is used when the LiDAR pose can't be confirmed [8].

### 2.2 Sheet mask and the tape frame

- **In:** `color.png`.
- **Out:** `sheet_mask.png`, and the count of sheet pixels inside the white tape frame [10][14].
- **Rule:** a 2-class LR-ASPP MobileNetV3 segmenter, labelled from SAM 3 masks and fixed by hand [10]. The station is
  done when fewer than `--min-inside-px` (500) sheet pixels are inside the frame on `--confirm` (2) pictures in a
  row [5].
- **Note:** the model file is only in Shreyan's checkout; `station_touch.sh` falls back to it, read-only [6].

### 2.3 Top-down grids

- **In:** the camera points, the LiDAR scan and the LiDAR calibration.
- **Out:** a `View`: the table plane, the work area, and per-cell heights, foreign points and LiDAR hints
  [11][12][8].
- **Rules:**
  - The table plane must sit near the calibrated table height and within 2° of level; with the tarp over most of
    the table, the biggest plane came out 7.4° tilted [11].
  - The LiDAR pose is re-found every capture. Its box gets bumped: it turned 3° and slid 4 mm within hours on 12-10.
    The pose must be confirmed by room alignment and/or the camera check, else the LiDAR is left out [12][28].
  - Heights come from the sheet's own pixels, with the mask eroded and cables taken out: the segmenter labels the
    arm's black cable lying on the tarp as sheet [7][8].

### 2.4 Where to pinch

**Ridge picker (a fold)** [7][26][27]
- **Out:** `pick.json` (grasp point, jaw line `ridge.yaw_deg`, `fold_height_m`, drop point for the pull),
  `object.npy`, and `ridge.png` / `ridge_snap.jpg` [8].
- **Rule:** a ridge cell on the sheet, in reach, at least 3 cm high and curved across. It must pass every one of
  these:
  - the open jaws straddle it: at most 70 mm wide at the fingertips' level, with at least 25 mm of fold above them;
  - it is a fold, not a pin or a bump;
  - the fingers' landing zone and the gripper body's zone are clear;
  - there is no foreign point in the jaws' footprint;
  - no drape: a flat top wider than 40 mm means the sheet lies over something.
- **`--nothing-under`:** tall folds may be pinched high up when the operator says nothing is under the sheet [27].

**Flat picker (fallback, touch only)** [9][37]
- **Rule:**
  - the sheet reaches at least 50 mm around the spot;
  - under the open fingers (radius 64 mm) nothing stands over 25 mm;
  - under the gripper body (radius 76 mm) nothing stands over 50 mm;
  - at most 20 foreign points;
  - it prefers the trailing side against the pull, and the jaws close across the pull.
- **Why:** with touch, a flat pinch gathers tarp (S3 step 5: 2/2 held [43]). Without touch it closes on air,
  which is why the ridge picker needs a fold.
- **Reach:** only spots that `plan_touch` can reach straight down are chosen [8].

### 2.5 Touch plan

- **In:** `pick.json` and the touched table plane `grasp/config/table_touch.json` (the capture's camera plane is
  accepted for dry runs only).
- **Out:** `plan.json` with `"mode": "touch"` [2][3].
- **Rules** [2]:
  - The gripper comes straight down, tilted only about the jaw axis (0, ±10, ±20°, smallest first), so both pads
    stay level.
  - **pre** (where the watched descent starts) puts the lowest fingertip corner at max(70 mm, crest − 57 mm + 30 mm):
    the gripper body, 57 mm above the fingertips, starts 30 mm above the crest.
  - **above** = pre + 40 mm.
  - The descent path from pre to table − 20 mm (the backstop) must solve smoothly, with no joint jumping more than
    0.5° per 10 ms tick, and stay out of the keep-out boxes.
  - The nominal grasp is the fingertips on the table, taken from the descent path; the press commands 8 mm deeper.
    `plan_place.py` releases 1 cm above the grasp height, so a nominal grasp at the press depth would put every drop
    pose too low ("tips_low") [16][36].
  - Lift: +10 cm.

### 2.6 Execution (`run_grasp.py` on a touch plan)

- **Out:**
  - `<cap>/touch.json`: kind, touch height, gripper reading, held;
  - `touch_descent.npz`: the monitor's per-tick log;
  - `exec/`: `stand_color.mp4` (top camera), `wrist_color.mp4`, `*_depth.npz`, `commands.npz` (100 Hz commands
    and measured joints, efforts), `robot.mcap` and `meta.json` [4][19].
- **Exit codes:** 0 placed, 3 error / blocked, 4 pinched nothing, 5 touch refused [4].
- **Station's reaction** [5]:
  - 4: the same fold is tried again next round;
  - 5 "high" (something solid under the tarp): that spot is skipped from then on;
  - 5 "low" / "no_table" / "cap": stop, a person checks the table and the plane (exit 2).

### 2.7 Judging the pull

The next round's picture compares the sheet around the last grasp point: a local IoU of 0.90 or more, together with
less than 10 % fewer sheet pixels in the frame, means the pull missed [5][15].

**Known wrong (S6a, §1.1):** when the tarp fills the camera's whole view, its mask cannot change, so a real pull reads
as "missed". To be replaced in S6c by a surface-change judge (§2.8).

### 2.8 Recursive pull (planned, S6c; Sun's idea, 12-10)

Sun: "we should consider a recursive technique as the rag is too long". One carry moves about 30 cm of tarp, and the
tarp is larger than the station, so the station is cleared by repeating the same small step on whatever tarp is
still inside the frame, until none is left:

```
clear(station):                                   # every call re-perceives: the tarp deforms
    picture (median depth) → tarp inside the frame A_k
    if A_k < --min-inside-px on 2 pictures in a row: return "clear"      # base case
    if no progress on the last 3 bites, or bites > --max-bites: stop for a person
    bite  = a touchable fold or flat patch inside the frame, within --edge-band of the pull edge,
            on the line toward the most tarp behind it (the trailing mass); jaws across the pull
    touch → press → slow pinch → hold check (gripper; S6b: camera after a 3 cm lift)
    pull  = drag low (fingertips 3–5 cm above the table, so the rest of the tarp follows by friction)
            along the pull direction as far as reach allows, release just outside the frame,
            the drop point moving along the edge each bite (no single pile that slides back)
    progress = A_k − A_{k+1} ≥ 3 % of A_k, OR the surface changed near the bite
               (depth change > 1 cm, or colour change > 60, over ≥ 20 % of a 15 cm window)
    return clear(station)                          # the same problem, with less tarp inside
```

- **Why "recursive":** each bite leaves the same problem, only smaller, and the stop test is the same as the
  station's "clear" test. In code it is a loop (`station_clear.py` already re-perceives every round); what is new is
  the bite choice near the pull edge, the low drag instead of lift-and-carry, the moving drop point, and a progress
  judge that can see motion inside a tarp that covers the view.
- **Alternative to test if reeling is slow: fold in halves.** Bite the trailing edge and lay it over toward the
  pull side; each fold halves the tarp's footprint, and after a few folds the bundle is lifted out in one carry. This
  needs the tarp's edge or corner to be found, which is hard on a heaped tarp.
- **Offline first:** the 19:17 → 19:19 picture pair must read "moved" (today it reads "missed"); then dry rounds
  must produce a sequence of bites that walks toward the trailing mass.
- **Done when (real, Sun at the e-stop):** the tarp inside the frame shrinks with each bite and the station reaches
  "clear", or at least halves, within `--max-bites`.

## 3. The touch rule and the safety layers

### 3.1 What the arm can feel

i2rt runs a PD loop in each motor (MIT mode): effort ≈ feedforward + kp·error − kd·velocity. A blocked arm therefore
shows as its fingertips falling behind their command, and the measured torque adds nothing the position error does
not [1].

Two measurements on 12-10 set the design [1][31][32][35][39][41]:

- **The lag size is friction, not force.**
  - The joints stick and slip: stalls of about 0.25 s, then jumps of 2–3 mm.
  - Friction holds the arm anywhere within about ±8.5 mm (±6 N) of its command.
  - Lag thresholds stopped descents in mid air: 3 mm stopped 2 of 3; 6 mm plus an end-of-path check stopped 3 of 6,
    all at the last tick.
- **Straight down the fingertips are stiff.**
  - 0.77 N/mm: Sun pushed the held fingertips 94 mm down by hand, reaching 72 N.
  - An 8 mm press is about 6 N; the scale read 5.1 N.
  - Motor torques through the arm's Jacobian give 5.0 N (2 % off), but only when referenced to the still arm above
    the spot.

### 3.2 The rule (`contact.TouchMonitor`, thresholds in `grasp/config/contact.json`) [1][23]

| What | Value | Meaning |
|---|---|---|
| descent | 10 mm/s, 0.3 s ramps, one precomputed IK row per 10 ms tick (`YamArm.stream`) | steady speed; no IK inside the loop |
| touch = stall | over the last 40 ticks the lowest fingertip corner moved down < 0.2 × the commanded descent, for 10 ticks in a row, only while the command cruises (≥ 0.8 × speed over the whole window) | the touch height is the measured height at the stall's first tick; the lag size is not used |
| band | table −10 … +15 mm | inside = "touch"; above = "high" (something solid under the tarp); below = "low" (the table isn't where it was touched) |
| caps | lag over its baseline > 15 mm (about 11 N straight down) or J4 lag > 3° | "cap": hold, then retreat; a safety net only |
| end of path, no stall | — | "no_table": retreat; never pinch in the air. The end lag is friction, not a touch, so touch descents always run on to the backstop |
| backstop | the path never commands the lowest corner below table − 20 mm (about 15 N) | refused before moving |
| press / retreat | 8 mm under the touch height / 30 mm up | |
| pinch / hold | close over 2.5 s keeping the press; gripper reading > 0.0055 = held | empty 0.0041 ± 0.0001; 1–4 layers 0.0070–0.0078; 8 layers about 0.012–0.015; the gripper's stall flag says nothing for tarp [42] |

Free-air margin: on 9 real descents the rule's longest stall streak was 1 tick of the 10 needed. It finds a hard stop
0.2–0.5 s after the stop begins [1][39].

### 3.3 Safety layers

1. **Nothing fast below pre.** On 12-10 at 18:25 a fast pre → start move hit a 58 mm scale given as 1 mm, with about
   20 N. Since then the watched descent starts at pre [34].
2. **Three force bounds:** the stall stop, the caps, and the backstop. The backstop is checked before anything moves
   [1][4].
3. **Gains check:** the arm's kp/kd must match those `contact.json` was measured with, else the run refuses. A local
   i2rt copy has J4 kp 40, the Orin 10 [1][4].
4. **A touch plan never runs blind:** the plan's `mode` decides how it runs, not a flag. Run as an ordinary plan, the
   pregrasp → grasp floor check stops it [4][24].
5. **`--go` refuses** a touch plan made on the camera plane (off by about 5 mm), a `contact.json` not measured on
   this arm, and a plan made with a different press or backstop [4].
6. **STOP file and lost motors** (as before): STOP holds the arm; a lost motor stops the moves (i2rt's control loop
   stops, so the arm is not held: support it). Motors are released only at the rest pose; anywhere else, gravity
   compensation, and the operator guides the arm home [4][17].
7. **Tracking error over 12°** aborts any move [17].

## 4. Reproduce on this YAM (Jetson AGX Orin)

The arm moves only in the steps marked **MOVES**, each with a person at the robot holding the e-stop.

1. **Machine** (README "On the Jetson AGX Orin" [25]):
   - after every boot, `sudo jetson_clocks` (without it i2rt's loop ran at about 90 Hz and tripped the motors'
     watchdog);
   - the YAM's USB-CAN adapter and the RealSense plugged into the Orin;
   - the Python with i2rt, pinocchio, pyrealsense2 and open3d: `~/projects/YAM_grasping_and_recog/.venv/bin/python`.
     The launchers below use it.
2. **Code:**
   - branch `feat/lidar-sheet-grasp` at `~/projects/YAM_grasping_and_recog-lidar` (on the Orin a copy, synced with
     `rsync -a --exclude .git --exclude grasp/runs --exclude __pycache__`);
   - site settings in `grasp/config/sites/yam-lab.env`: rest pose, bins, keep-out boxes, band, sheet model.
3. **LiDAR** (optional; with `--lidar auto` the camera alone also works):
   - driver `bash ~/projects/rslidar_ws/start_lidar.sh &`, then `bash grasp/tools/lidar_server.sh &` [13];
   - calibrate once: `PYTHONPATH=. $PY grasp/tools/lidar_calib.py capture --out grasp/runs/lidarcal_<ts>`, then
     `... solve grasp/runs/lidarcal_<ts> --write` [13].
4. **Camera calibrations, once per setup:**
   - hand-eye `grasp/handeye.py collect` / `fit --install` → `grasp/config/T_base_cam.json` (aim for an rms under
     5 mm) [25];
   - the tape frame: `python grasp/sheet_frame.py --setup <stand image with no sheet> --weights <SAM 3>` (see its
     docstring) [14].
5. **Touch thresholds** (S3; `bash grasp/tools/touch_test.sh <mode> ... [--go]`, run without `--go` first: it plans
   only) [20]:
   1. `touch_test.sh free --at 0.10,-0.25 --n 3 --go` (**MOVES**, fingertips 11 → 3 cm in free air). It needs
      0 false stops and a longest stall streak of at most half of `hold_ticks`. Add `--save-config` to write the
      arm's gains into `grasp/config/contact.json` (needs at least 3 clean descents) [39].
   2. `touch_test.sh touch --at 0.0,-0.2 --at 0.25,-0.2 --at 0.1,-0.4 --save-plane --go` (**MOVES**) → the touched
      table plane `grasp/config/table_touch.json`. It is refused if the rms is over 2 mm. On 12-10, 4 spots gave an
      rms of 0.05 mm [40].
   3. `touch_test.sh press --at 0.10,-0.25 --surface-mm <scale height in mm> --go` (**MOVES**). The arm waits
      straight above the spot so the scale can be slid under it; type the grams. This gives force vs press
      (12-10: 8 mm → 520 g) [41][33].
   4. `touch_test.sh grip --go` (the arm stays still; the gripper closes on 0, 1, 2, 4… layers held by hand). Set
      `hold_min` between the empty and the 1-layer reading (12-10: 0.0041 vs 0.0070 → 0.0055) [42].
   5. Optional, `touch_test.sh pinch --at 0.10,-0.25 --n 2 --go` (**MOVES**): touch, press, slow close, lift 10 cm,
      and you type whether the tarp is held (12-10: 2/2) [43].
6. **Dry round on the live scene** (no motion): `bash grasp/tools/station_touch.sh --tarp-only [--flat-pinch]`.
   It should end with `[station] dry run ok: sheet tarp at [x, y] → [x, y]`. If it stops with "no fold to pinch",
   arrange the tarp (step 7) [6].
7. **Scene:** the pickers need one of these within straight-down reach, in front of the arm in the middle of the frame
   (the 16:28 fold was at (0.13, −0.25) m) [21][44]:
   - a fold whose base fits between the open jaws: at most 70 mm wide at the fingertips' level (8 mm up), at least
     about 3.5 cm tall (25 mm of fold above the fingertips);
   - with `--flat-pinch`, a patch of tarp lying flat (wrinkles under 25 mm) at least about 15 cm across, with no
     cable on it.
8. **First real round:** `bash grasp/tools/station_touch.sh --tarp-only --max-attempts 1 --go` (**MOVES**; one move,
   then one more picture to judge it). Then run without `--max-attempts` (default 20 moves, stops after 3 failures in
   a row) [5][6].
9. **Offline check of a saved capture** (copy it first: the tools rewrite their outputs in the folder):
   `touch_plan.py <copy>` → `plan_place.py <copy> --at=<drop> --carry-h 0.08` →
   `run_grasp.py <copy> --start=<rest>` (dry) → `run_grasp.py <copy> --fake --fake-grip 0.009` (a virtual table)
   [3][4][18][44].
10. **Tests:** `PYTHONPATH=. python -m unittest discover -s tests` (needs pinocchio; on the Orin) [24].

## 5. Port to another arm (Unitree G1 arm, OpenArm)

**Nothing here has been run on another arm.** The table says what should carry over and what must be redone.

| Part | Reusable as is? | What to do on the new arm |
|---|---|---|
| Sheet segmenter, tape frame, grids, ridge / flat pickers [7][8][9][10][11] | yes (camera side) | new hand-eye `T_base_cam`, LiDAR `T_base_lidar` if used, tape frame outline; `GRASP_BAND` = the new reach |
| Touch rule `contact.TouchMonitor` [1] | yes, for any arm that streams joint commands and reports measured joints at about 100 Hz | re-measure every threshold (below) |
| Descent path `contact.descend_path`, `touch_pose` [1] | yes, given an IK with `solve`, `fk_T`, `within_limits`, `clamp`, `lo`/`hi`, `random_q` (as `ik/yam_ik.py`) | IK on the new URDF, with frames for the flange and the TCP |
| Touch plan `touch_grasp.plan_touch` [2] | yes | `PALM_H` (fingertips to the gripper body), the tilt list, the IK seeds and IK box (`grasp/arm.py`), keep-out boxes |
| Gripper geometry [22] | no | a new `*_gripper.json`: `flange_to_tip_m`, `tip_corner_half_x_m` / `_y_m` (the open fingertip corners), `max_opening_m`. If the G1 carries a multi-finger hand rather than parallel jaws, the corner model, the pinch and the hold reading must be redefined |
| Arm adapter (`YamArm`) [17] | no | re-implement: `q()`, `gripper()`, `stream(Q, on_tick)` at 100 Hz with a per-tick callback and the STOP file, `move_to(q, dps, from_cmd=...)`, `set_gripper(g, s, hold="cmd")` (closing while keeping the last arm command, i.e. the press), `gains()`, `alive()`, `hold()`, `gravity_comp()`, `save_commands()` |
| Fake arm [18] | yes, with the new IK | — |
| Station loop, run_grasp, recorder [4][5][19] | yes | arm-specific exits: rest pose, release rules (`shutdown`), connect |
| Thresholds `contact.json`, `table_touch.json` [23] | **no** | S3 on the new arm (porting step 5 below) |

**Assumptions to check first:**
- The joints are position-controlled through a PD loop, so a blocked fingertip shows as a stall while the command
  keeps descending. The YAM (i2rt MIT mode) and OpenArm (Damiao motors, the same MIT-style PD) are like this. Unitree's
  low-level command also carries per-joint q, dq, kp, kd and tau; verify this on the G1 before relying on it.
- The gripper's position reading separates empty from 1 layer of tarp. On the YAM that is 0.0041 vs 0.0070, a gap of
  3 per mille of full travel.
- The table under the tarp is rigid. A soft or springy surface stalls later, or not at all ("no_table").

**Porting steps, each with a "done when":**
1. **Arm adapter + IK.** Done when `tests/test_contact.py` and `tests/test_touch_grasp.py` pass against a fake of the
   new arm, and a 1 cm `move_to` on the real arm writes `commands.npz` with measured joints [24].
2. **Gripper geometry.** Done when a ruler confirms the open fingertip corners and `flange_to_tip`, and `touch_pose`
   keeps both pads level (test) [1][22].
3. **Reach.** Done when `grasp/tools/touch_reach.py --cap <capture>` shows straight-down reach over the station
   [21]. On the YAM, plan.py's 8 + 10 cm approach reached straight down in only 12 of 180 cells, the low 4 + 4 cm
   approach in 129 (S0).
4. **Cameras.** Done when the hand-eye rms is under 5 mm and a station dry round draws the fold where it is [8][25].
5. **Thresholds (S3).** Done when:
   - **free air:** 0 false stops over at least 3 descents, longest stall streak ≤ `hold_ticks`/2 → `contact.json`
     with the arm's gains;
   - **touch:** at least 3 table touches, plane rms ≤ 2 mm → `table_touch.json`;
   - **press:** grams on a scale for the chosen `press_mm`; keep the force acceptable for the new arm and the table;
   - **grip:** empty vs 1 layer → `hold_min` between them.
   
   Tighten or widen `speed_window`, `hold_ticks` and `speed_ratio` only from these logs (`contact.replay`,
   `max_stall_run`) [1][20].
6. **Dry rounds.** Done when `station_touch.sh`-style dry rounds and `--fake` rounds pass on saved captures [44].
7. **Real round** with `--max-attempts 1`, a person at the e-stop.

## 6. Known limits and next steps

- **S6a** (done 12-10 19:17, §1.1): one real touch grasp; touched, pinched a thin bite, pulled one fold.
- **S6b:** a camera hold check at the lift pose (the stand camera sees the tarp lifted near the gripper), plus one
  retry at the same spot before giving up. A reading just over `hold_min` (0.0055–0.0068) counts as a thin bite:
  press 4 mm deeper and close again before lifting.
- **S6c (Sun's recursive pull, §2.8):**
  1. surface-change progress judge (`grasp/tools/sheet_loop.py`), checked on the 19:17 → 19:19 pair;
  2. bite choice near the pull edge toward the trailing mass (`grasp/tools/sheet_ridge.py`, `grasp/sheet_flat.py`);
  3. low drag and a drop point that moves along the edge (`grasp/tools/plan_place.py`);
  4. bite loop with `--max-bites` and the no-progress stop (`grasp/tools/station_clear.py --reel`);
  5. dry rounds, then real rounds with Sun at the e-stop.
- **Heaped tarp:**
  - Every saved scene (17 captures: 12-04, 12-07, 12-10) is heaped. No flat spot passes the 25 mm rule; most billows
    are too wide to straddle.
  - On the live 19:01 scene the tarp's median height was 96 mm (10th percentile 48 mm), so the station stopped for a
    person [45].
  - Open question for Sun: also press down onto billows (the gripper body squashes the tarp before the table stalls
    it).
- **Slow descents for tall folds:** pre is set by the crest, so descents take 12–20 s at 10 mm/s [44]. A faster
  approach above the crest would need its own checks.
- **Reach:** 2 of 11 saved folds are out of straight-down reach; the loop then tries the next fold, up to
  `--ridge-tries` 4 [5][44].
- **Objects on the tarp:** the same touch-down before GraspGenX grasps, and the gripper stall as their hold check
  (later).
- Files over 300 lines (`sheet_ridge.py`, `contact.py`, `run_grasp.py`, `station_clear.py`, `touch_test.py`,
  `lidar_calib.py`) are candidates for a refactor.

## 7. References

Repo files (branch `feat/lidar-sheet-grasp`):
1. `grasp/contact.py`: `TouchConfig`, `TouchMonitor`, `descend_path`, `touch_pose`, `touch_down`, `replay`,
   `max_stall_run`, `check_gains`; the module docstring holds the 12-10 measurements.
2. `grasp/touch_grasp.py`: `pre_height`, `plan_touch`, `plan_json`, `pinch` (`PALM_H`, `PALM_CLEAR`, `PRE_MIN`,
   `ABOVE`, `LIFT`, `TILTS`).
3. `grasp/tools/touch_plan.py`: `main`, `table_plane`.
4. `grasp/run_grasp.py`: `main` (touch plans), `touch_refusal`, `touch_step`, `check_segment`, `shutdown`.
5. `grasp/tools/station_clear.py`: `main`, `touch_outcome`, `next_action`, `place_at`.
6. `grasp/tools/station_touch.sh`: the one-line launcher.
7. `grasp/sheet_ridge.py`: `find`, `assess`, `score`, `grasp_poses` (`TIP_H`, `MAX_WIDTH`, `MIN_GRIP`, `LAND`,
   `BODY`, `BODY_UP`, `FOREIGN_N`).
8. `grasp/tools/sheet_ridge.py`: `main`, `capture_into`, `ridge_grids`, `first_touchable`.
9. `grasp/sheet_flat.py`: `flat_spots` (`FLAT_R`, `FLAT_MAX_H`, `FLAT_KNOWN`, `FLAT_SPACING`).
10. `grasp/sheet_seg.py`: `SheetSegmenter`, `build_model` (LR-ASPP MobileNetV3-Large, 2 classes).
11. `grasp/lidar_view.py`: `View`, `build`.
12. `grasp/lidar_pose.py`: pose candidates and the camera check.
13. `grasp/tools/lidar_calib.py` (`capture`, `solve`), `grasp/tools/lidar_server.sh`.
14. `grasp/sheet_frame.py`: the white tape frame (`--setup`, `sheet_inside`).
15. `grasp/tools/sheet_loop.py`: `local_iou`, `RetryState`.
16. `grasp/tools/plan_place.py`: carry and place poses.
17. `grasp/yam_robot.py`: `YamArm` (`stream`, `move_to(from_cmd)`, `set_gripper(hold="cmd")`, `gains`, `alive`, `hold`,
    `STOP_FILE`, `RATE_HZ` 100).
18. `grasp/fake_robot.py`: `FakeTableRobot` (virtual table, `grip_closed`).
19. `grasp/recorder.py`: `exec/` recording (`stand_color.mp4` = top camera).
20. `grasp/tools/touch_test.py`, `grasp/tools/touch_test.sh`: S3 modes `free` / `touch` / `press` / `pinch` / `grip`.
21. `grasp/tools/touch_reach.py`: S0 reach map.
22. `grasp/config/yam_gripper.json`: gripper geometry (`flange_to_tip_m` 0.1468, `tip_corner_half_x_m` 0.054,
    `max_opening_m` 0.094).
23. `grasp/config/contact.json`, `grasp/config/table_touch.json`: on the Orin only, not in git. The touched plane is
    n [−0.0003, 0.0076, 1.0], d +0.0005.
24. `tests/test_contact.py`, `tests/test_touch_grasp.py` (fixtures `tests/data/touch_free_20261210*`).
25. `README.md`: "On the Jetson AGX Orin", "Bring-up".

Commits on `feat/lidar-sheet-grasp`:

26. `2d52848` ridge picker (P3).
27. `237bd83` `--nothing-under`.
28. `fc1b9cf` LiDAR pose re-found every capture, checked by the camera and the IMU.
29. `84ef000` station loop `station_clear.py` (`f4072aa` `--tarp-only`).
30. `47cf5f2`, `c7a3797` touch-down tools: contact monitor, fake arm, reach map, touch test, `--surface-mm`.
31. `159f335` touch rule made robust to stick-slip.
32. `4a82bd7` touch = stall while cruising only.
33. `ff45767` press: wait above the spot for the scale.
34. `184260b` watched descent from pre; no fast move below pre.
35. `d38aebb` stiffness and friction notes from Sun's hand push.
36. `c6ab4e3` S5: the touch grasp in `run_grasp` and `station_clear`.
37. `6ceeb70` S5: flat-pinch fallback and `station_touch.sh`.

Runs on the Orin (`~/projects/YAM_grasping_and_recog-lidar/grasp/runs/`, not in git):

38. `cap_station_20261210_162832`, `station_clear_20261210_162832.csv`: the first real move (16:28), closed on nothing.
39. `touch_test/free_20261210_173317`, `touch_test/free_20261210_175040`: free-air descents (S3 step 1).
40. `touch_test/touch_20261210_180518`: 4 table touches (S3 step 2).
41. `touch_test/press_20261210_181548` (hand push, 72 N at 94 mm), `touch_test/press_20261210_182907` (8 mm → 520 g):
    S3 step 3.
42. `touch_test/grip_20261210_183312`: gripper readings per tarp layer (S3 step 4).
43. `touch_test/pinch_20261210_183827`: 2 flat tarp pinches held, 2 refused over a wooden block (S3 step 5).
44. `touch_dry_20261210_185637`: S5 dry and fake rounds on copies of the 11 saved 12-10 folds.
45. `station_clear_20261210_185738.csv`, `_190102.csv`, `_190523.csv`: live dry rounds; the tarp was heaped, no fold,
    no flat spot.
46. `cap_station_20261210_191710/` (`pick.json`, `plan.json`, `touch.json`, `station.log`, `exec/`: `stand_color.mp4`
    top camera, `wrist_color.mp4`, `commands.npz`, `touch_descent.npz`, `robot.mcap`) and
    `station_clear_20261210_191710.csv`: the first real touch grasp in the station loop (S6a).
47. `station_clear_20261210_191710_top.mp4` (48.7 s, made by `grasp/tools/station_video.py`): the round's pictures and
    the top-camera video with the wrist camera inset.
48. `cap_station_20261210_191917/` (`color.png`, `sheet_mask.png`, `meta.json`): the judging picture after the pull.

Copies of 46–48 and the logs are on Kota's PC in `~/projects/suraj/runs/2026-12-10_s6a/` (the Orin was shut down
after the run). The pictures in §1.1 are `grasp/docs/img/s6a_*.jpg`.

Notes: the 12-10 Notion page https://app.notion.com/p/432194a1c562810aa89fc93140164f37 (S3 steps and the S0–S7 plan).
