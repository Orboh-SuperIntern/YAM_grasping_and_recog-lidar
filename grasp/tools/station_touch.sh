#!/usr/bin/env bash
# The station loop with the touch grasp (grasp/tools/station_clear.py --touch; plan step S5/S6a, 2026-12-10, Sun) in
# one line, from any folder: goes to the repo, loads the site settings (grasp/config/sites/yam-lab.env), uses the
# sheet segmenter from Shreyan's checkout when this one has no copy (read only), and with --go pins the Orin's clocks
# (sudo -n jetson_clocks). **--go moves the arm**: a person at the robot, e-stop in hand. Every arm move is recorded
# by grasp/run_grasp.py into <cap>/exec/ (stand_color.mp4 = the top camera, wrist_color.mp4, robot.mcap, ...).
#
#   bash ~/projects/YAM_grasping_and_recog-lidar/grasp/tools/station_touch.sh --tarp-only                          # dry
#   bash ~/projects/YAM_grasping_and_recog-lidar/grasp/tools/station_touch.sh --tarp-only --max-attempts 1 --go    # moves
#   ... --go --skip-calib     # without the pre-run check (grasp/tools/station_calib.py) first
#
# From the PC: ssh -t orboh@192.168.55.1 bash ~/projects/YAM_grasping_and_recog-lidar/grasp/tools/station_touch.sh ...
set -e
cd "$(dirname "$(readlink -f "$0")")/../.."
set -a
. grasp/config/sites/yam-lab.env
set +a
export PYTHONPATH=.
# the arm driver (i2rt) is only in Shreyan's venv (used read-only, as for touch_test.sh)
PY=${PY:-$HOME/projects/YAM_grasping_and_recog/.venv/bin/python}
SEG=$GRASP_SHEET_SEG
[ -f "$SEG" ] || SEG=$HOME/projects/YAM_grasping_and_recog/$GRASP_SHEET_SEG
# With --go the pre-run check (grasp/tools/station_calib.py: clock, camera marker, LiDAR from the arm) runs first,
# moving the arm through its calibration poses; --skip-calib leaves it out.
ARGS=()
CALIB=1
for x in "$@"; do
  if [ "$x" = "--skip-calib" ]; then CALIB=0; else ARGS+=("$x"); fi
done
case " $* " in
  *" --go "*)
    sudo -n jetson_clocks 2>/dev/null || echo "[station] could not run 'sudo jetson_clocks' (run it once by hand)"
    [ "$CALIB" = 1 ] && ARGS+=(--calibrate-first) ;;
esac
exec "$PY" -u grasp/tools/station_clear.py --touch --seg-model "$SEG" "${ARGS[@]}"
