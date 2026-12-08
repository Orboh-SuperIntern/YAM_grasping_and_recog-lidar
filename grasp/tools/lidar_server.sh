#!/usr/bin/env bash
# Start the LiDAR snapshot server on the Orin (2026-12-08, Sun). Moves nothing.
# The LiDAR driver must be running: bash ~/projects/rslidar_ws/start_lidar.sh
#
#   bash grasp/tools/lidar_server.sh [--keep 2.0] [--address tcp://127.0.0.1:5562]
#
# Settings: RSLIDAR_WS (default ~/projects/rslidar_ws), LIDAR_CPUS (default 10,11; empty = not pinned),
# LIDAR_NICE (default 5). It runs with the system python3 (ROS 2 Jazzy is built for it), never the recog venv
# or conda; the grasp code talks to it through grasp/lidar.py (LidarClient) without ROS.
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WS="${RSLIDAR_WS:-$HOME/projects/rslidar_ws}"

# system python only: drop a venv/conda that may be active in this shell
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH CONDA_PREFIX CONDA_DEFAULT_ENV
unset RMW_IMPLEMENTATION ROS_LOCALHOST_ONLY CYCLONEDDS_URI
# Same FastDDS profile as the driver: whole clouds through shared memory, DDS UDP on 127.0.0.1 only
export FASTRTPS_DEFAULT_PROFILES_FILE="$WS/fastdds_lidar.xml"
if [[ ! -f "$FASTRTPS_DEFAULT_PROFILES_FILE" ]]; then
  echo "[lidar_server] $FASTRTPS_DEFAULT_PROFILES_FILE not found (set RSLIDAR_WS)" >&2
  exit 1
fi
set +e
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
set -e

CPUS="${LIDAR_CPUS-10,11}"
PREFIX=()
if [[ -n "$CPUS" ]]; then
  PREFIX=(taskset -c "$CPUS")
fi
exec "${PREFIX[@]}" nice -n "${LIDAR_NICE:-5}" /usr/bin/python3 -s "$REPO/grasp/tools/lidar_server.py" "$@"
