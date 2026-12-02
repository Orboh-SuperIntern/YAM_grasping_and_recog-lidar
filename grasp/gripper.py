"""Gripper dimensions (YAM stock linear_4310 by default). numpy/json only, so every venv can import it.

GRASP_GRIPPER_JSON overrides the file (grasp/config/yam_gripper.json), GRASP_SWEEP_JSON the GraspGenX sweep box
(grasp/config/yam_sweep.json). Frame = flange: +Z approach, +X closing, +Y jaw thickness (GraspGenX convention).
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
GRIPPER_JSON = os.environ.get("GRASP_GRIPPER_JSON", os.path.join(HERE, "config", "yam_gripper.json"))
SWEEP_JSON = os.environ.get("GRASP_SWEEP_JSON", os.path.join(HERE, "config", "yam_sweep.json"))
CFG = json.load(open(GRIPPER_JSON))

TIP = float(CFG["flange_to_tip_m"])                       # flange -> fingertips [m]
TCP = TIP - float(CFG.get("tcp_back_from_tip_m", 0.015))  # point the planner aims at the object [m]
MAX_OPEN = float(os.environ.get("GRASP_GRIPPER_OPEN_WIDTH", CFG["max_opening_m"]))  # inner gap when commanded open [m]
FINGER_HALF_THICK = float(CFG["finger_half_thick_m"])
FINGER_WIDTH = float(CFG["finger_width_m"])
FACE_LEN = float(CFG["face_len_m"])
CORNER_X = float(CFG["tip_corner_half_x_m"])  # fingertip outer corners used for the floor check
CORNER_Y = float(CFG["tip_corner_half_y_m"])
OPEN = float(os.environ.get("GRASP_GRIPPER_OPEN", CFG["gripper_open"]))     # i2rt command, 1 = open
CLOSE = float(os.environ.get("GRASP_GRIPPER_CLOSE", CFG["gripper_close"]))  # i2rt command, 0 = closed
