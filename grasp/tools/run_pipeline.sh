#!/usr/bin/env bash
# Sort the table with one YAM arm: capture → YOLOE-26 masks → rule-based target → SigLIP2 material → GraspGenX + IK
# → place by material → real arm, repeated until nothing pickable is left.
# Ported from the OpenArm run_pipeline.sh (legacy_openarm/grasp/tools/run_pipeline.sh): one arm, local fixed camera,
# no cuRobo servers, one Python env for everything except the GraspGenX server.
#
#   bash grasp/tools/run_pipeline.sh <cap_dir>          # an existing capture, no arm motion (dry run at the end)
#   bash grasp/tools/run_pipeline.sh --live             # capture with the camera, plan, dry run (no arm motion)
#   bash grasp/tools/run_pipeline.sh --live --go [--n 5]
#       **The arm moves**: only with a person at the robot. Repeats until nothing pickable is left (or --n rounds).
#   Stop: Ctrl-C, or touch ~/grasp_runs/STOP (the current move stops and the arm holds).
#
#   Other options: [--site yam-lab] [--no-yoloe] [--q j1,..,j6] [--snap-args "..."] [--plan-args "..."]
#                  [--place-args "..."] [--run-args "..."]
#
# Needs: the GraspGenX server (GRASP_GRASPGEN_HOST:GRASP_GRASPGEN_PORT, default localhost:5556),
#        grasp/config/T_base_cam.json (grasp/handeye.py), the CAN interface up (sudo ip link set can0 up type can bitrate 1000000).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${GRASP_PY:-$REPO/.venv/bin/python}
SITE=yam-lab; YOLOE=1; Q=""; LIVE=0; GO=0; N=0
SNAP_ARGS="--isolation-gap 0.05"
PLAN_ARGS="--obstacle-objects --max-tilt 45 --rounds 1 --per-call 600 --min-score 0.5 --max-try 200 --floor-clear 0.006 --raise-to-clear 0.03 --jaw-clear 0.008"
PLACE_ARGS="--yaw-auto --carry-h 0.08"
RUN_ARGS=""
CAP=""
while [ $# -gt 0 ]; do
  case $1 in
    --site) SITE=$2; shift 2;;
    --no-yoloe) YOLOE=0; shift;;
    --q) Q=$2; shift 2;;
    --live) LIVE=1; shift;;
    --go) GO=1; shift;;
    --n) N=$2; shift 2;;
    --snap-args) SNAP_ARGS=$2; shift 2;;
    --plan-args) PLAN_ARGS=$2; shift 2;;
    --place-args) PLACE_ARGS=$2; shift 2;;
    --run-args) RUN_ARGS=$2; shift 2;;
    -h|--help) sed -n 2,18p "$0"; exit 0;;
    *) CAP=$1; shift;;
  esac
done
[ $LIVE = 1 ] || [ -n "$CAP" ] || { echo "[pipeline] usage: run_pipeline.sh <cap_dir> | --live [--go]" >&2; exit 2; }
[ $GO = 0 ] || [ $LIVE = 1 ] || { echo "[pipeline] --go needs --live (never move the arm on an old picture)" >&2; exit 2; }
[ -x "$PY" ] || { echo "[pipeline] no Python at $PY (create .venv, see README)" >&2; exit 2; }
if [ $LIVE = 0 ] || [ $GO = 0 ]; then N=1; elif [ "$N" = 0 ]; then N=${MAX_ROUNDS:-30}; fi

[ -f "$REPO/grasp/config/sites/$SITE.env" ] && { set -a; . "$REPO/grasp/config/sites/$SITE.env"; set +a; }
# ROS (e.g. /opt/ros/noetic/lib) on LD_LIBRARY_PATH makes pinocchio load the wrong boost: drop it
export LD_LIBRARY_PATH=$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '/opt/ros' | paste -sd: -)
export PYTHONPATH=$REPO${GRASPGENX_DIR:+:$GRASPGENX_DIR}
Q=${Q:-${GRASP_REST:-0,0,0,0,0,0}}
cd "$REPO"
mkdir -p grasp/runs ~/grasp_runs
rm -f ~/grasp_runs/STOP
LOG=grasp/runs/pipeline_$(date +%Y%m%d_%H%M%S).csv
echo "n,cap,material,conf,isolated,plan,place,result,seconds" > "$LOG"

el() { printf '%.1f' "$(echo "$(date +%s.%N) - $1" | bc)"; }
step() { echo "=== [pipeline] $1"; }
PLACED=""

skip_here() {  # remember an object we could not plan / place, so the next round picks another one
  PLACED="${PLACED:+$PLACED;}$($PY -c "import json,sys;c=json.load(open(sys.argv[1]))['chosen']['centroid'];print('%.3f,%.3f,0.03'%tuple(c))" "$1/pick.json" 2>/dev/null || true)"
  echo "[pipeline] this object is skipped from the next round on"
}

one() {  # one round. 0 = placed (or dry run ok), 1 = nothing to pick, 2 = no plan / no place, 3 = arm error, 4 = missed
  local k=$1 src=$2 t0 NAME D mat="" conf="" iso="" res
  t0=$(date +%s.%N)
  NAME=$(basename "$src")
  step "#$k 1/4 segment, target, material ($NAME)"
  $PY grasp/tools/snap.py ${src:+--cap "$src"} --no-view $SNAP_ARGS $([ $YOLOE = 1 ] && echo --yoloe) \
      --self-q="$Q" --self-r 0.03 --self-drop 0.04 ${PLACED:+--exclude-xy=$PLACED} --exclude-r 0.10 2>&1 \
      | grep -E "^\[snap\]|$NAME \||masks found" || true
  D=$REPO/grasp/runs/$NAME
  if [ ! -f "$D/object.npy" ]; then echo "$k,$NAME,,,,,,nothing,$(el $t0)" >> "$LOG"; return 1; fi
  if [ $YOLOE = 1 ]; then
    read -r mat conf iso < <($PY -c "import json,sys;c=json.load(open(sys.argv[1]))['chosen'];print(c['material'],round(c['mat_conf'],2),c['isolated'])" "$D/pick.json")
    echo "[pipeline] material $mat ($conf), $([ "$iso" = True ] && echo isolated || echo on the heap)"
  fi

  step "#$k 2/4 grasp + IK"
  # GraspGenX samples differ every call; thin objects often keep only a few top-down grasps, so retry
  local tries=${PLAN_TRIES:-4}
  rm -f "$D/plan.json"
  for i in $(seq 1 "$tries"); do
    $PY grasp/plan.py "$D" --q="$Q" --reinfer --no-render $PLAN_ARGS 2>&1 | grep -E "chosen|Error|no candidate|filters" || true
    [ -f "$D/plan.json" ] && break
    echo "[pipeline] plan try $i: nothing"
  done
  if [ ! -f "$D/plan.json" ]; then echo "$k,$NAME,$mat,$conf,$iso,fail,,noplan,$(el $t0)" >> "$LOG"; skip_here "$D"; return 2; fi

  step "#$k 3/4 place"
  for f in 1.0 0.75 0.5; do  # same direction / bin, shorter distance if out of reach
    $PY grasp/tools/plan_place.py "$D" $([ $YOLOE = 1 ] && echo --by-material) --scale "$f" $PLACE_ARGS 2>&1 \
        | grep "^\[place\]" | tail -2 || true
    grep -q q_place_deg "$D/plan.json" && break
  done
  if ! grep -q q_place_deg "$D/plan.json"; then echo "$k,$NAME,$mat,$conf,$iso,ok,fail,noplace,$(el $t0)" >> "$LOG"; skip_here "$D"; return 2; fi

  if [ $GO = 0 ]; then
    step "#$k 4/4 dry run (no --go, the arm does not move)"
    $PY grasp/run_grasp.py "$D" --start="$Q" $RUN_ARGS 2>&1 | grep -E "DRY RUN|Blocked|check ok|Error" || true
    echo "$k,$NAME,$mat,$conf,$iso,ok,ok,dry,$(el $t0)" >> "$LOG"
    return 0
  fi
  [ -f ~/grasp_runs/STOP ] && { echo "[pipeline] STOP file: not moving"; return 3; }
  step "#$k 4/4 real arm (MOVING)"
  local rc=0
  set +e
  $PY -u grasp/run_grasp.py "$D" --go $RUN_ARGS 2>&1 | tee "$D/run.log"
  rc=${PIPESTATUS[0]}
  set -e
  case $rc in 0) res=placed;; 4) res=missed;; *) res=error;; esac
  echo "$k,$NAME,$mat,$conf,$iso,ok,ok,$res,$(el $t0)" >> "$LOG"
  echo "[pipeline] #$k $res ($(el $t0) s)"
  [ $res = placed ] && PLACED="${PLACED:+$PLACED;}$($PY -c "import json,sys;p=json.load(open(sys.argv[1]));print('%.3f,%.3f'%tuple(p['place_target_xy']))" "$D/plan.json")"
  case $res in placed) return 0;; missed) return 4;; *) return 3;; esac
}

T0=$(date +%s.%N); fails=0
echo "[pipeline] up to $N rounds; ends when nothing pickable is left, after 3 failures in a row, or on STOP"
for k in $(seq 1 "$N"); do
  [ -f ~/grasp_runs/STOP ] && { echo "[pipeline] STOP"; break; }
  src=$([ $LIVE = 1 ] && echo "" || echo "$CAP")
  if [ $LIVE = 1 ]; then  # capture here so the folder name is known
    src=$REPO/grasp/runs/cap_$(date +%Y%m%d_%H%M%S)
    $PY grasp/capture.py --out "$src" --warmup 8 --temporal 4 >/dev/null
  fi
  rc=0; one "$k" "$src" || rc=$?
  case $rc in
    1) echo "[pipeline] nothing left to pick: done"; break;;
    3) echo "[pipeline] arm error: stopping (see $src/run.log)"; break;;
    2|4) fails=$((fails+1)); [ $fails -ge 3 ] && { echo "[pipeline] 3 failures in a row: stopping"; break; };;
    0) fails=0;;
  esac
done
echo; column -s, -t "$LOG"; echo "[pipeline] total $(el $T0) s, log $LOG"
