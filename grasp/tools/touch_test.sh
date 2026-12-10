#!/usr/bin/env bash
# Touch test (grasp/tools/touch_test.py) in one line, from any folder: goes to the repo, loads the site settings
# (grasp/config/sites/yam-lab.env) and, with --go, pins the Orin's clocks (sudo -n jetson_clocks). **--go moves the arm.**
#
#   bash ~/projects/YAM_grasping_and_recog-lidar/grasp/tools/touch_test.sh free --at 0.10,-0.25 --n 3        # plan only
#   bash ~/projects/YAM_grasping_and_recog-lidar/grasp/tools/touch_test.sh free --at 0.10,-0.25 --n 3 --go   # moves
#
# From the PC: ssh -t orboh@192.168.55.1 bash ~/projects/YAM_grasping_and_recog-lidar/grasp/tools/touch_test.sh ...
set -e
cd "$(dirname "$(readlink -f "$0")")/../.."
set -a
. grasp/config/sites/yam-lab.env
set +a
export PYTHONPATH=.
# the arm driver (i2rt) is only in Shreyan's venv (used read-only, as for station_clear.py --go on 12-10)
PY=${PY:-$HOME/projects/YAM_grasping_and_recog/.venv/bin/python}
case " $* " in
  *" --go "*) sudo -n jetson_clocks 2>/dev/null || echo "[touch] could not run 'sudo jetson_clocks' (run it once by hand)" ;;
esac
exec "$PY" grasp/tools/touch_test.py "$@"
