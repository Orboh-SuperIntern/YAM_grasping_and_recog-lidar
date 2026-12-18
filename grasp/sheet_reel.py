"""Reel the tarp out of the tape frame, one bite at a time (plan step S6c, 2026-12-15; Sun's recursive pull, 12-10).
numpy only; **moves nothing.**

Why: on 12-10 19:17 one touch grasp moved one fold, but the tarp stayed in the frame. The frame is about 70 cm along
the pull (base x -0.28 .. +0.41 m to the left), the tarp is much larger than the frame, and the bite was 41 cm from the
exit edge: with the 8 cm margin and the 40 cm cap on the pull, the drop point (-0.25, -0.10) was still inside the frame.

A bite dragged a distance D moves the tarp behind it by about D (minus the slack it takes up first). So each round:
  - the drag goes straight out through the pile edge: the frame's side facing the pull side (pile_edge), along its
    outward normal. (The image's "left" is (-0.98, +0.18) on the table, so a bite near the frame's top edge left
    through that edge, beside the arm: offline 12-15, tarp4b);
  - only tarp **inside** the frame is bitten (MIN_EXIT): never the pile already outside it;
  - how far the arm can drag (reach_drag): the frame lies around the arm's base, so dragging left swings the base
    joint, and grasp/tools/plan_place.py refuses a place pose more than 90 deg of joint motion from the grasp. Offline
    12-15 (19:17 bite at x 0.14, place planner): reachable to x -0.15, not -0.25; the 19:19 bite at x 0.0 reached
    x -0.375 past the edge with a 3 cm carry (an 8 cm carry failed there). Estimated here as: the drop within
    SWING_DEG of the bite around the base, and within R_MAX of it;
  - score = the reachable drag + OUT_BONUS when it ends past the frame's edge: the longest drag first, and of two
    alike the one that takes tarp out now. A far bite is dragged as far as the arm goes and ends inside; the next
    round bites the same tarp nearer the edge (that is the recursion). Quality (r.score, 0.5-1) only breaks ties;
  - the drop point is the bite's exit point plus `margin`, stepped along the frame's edge away from earlier drops, so
    the tarp builds a long pile beside the frame instead of one heap that slides back in.
"""
from __future__ import annotations

import numpy as np

REEL_MARGIN = 0.08    # drop this far past the frame's edge [m] (the tape band is about 3 cm)
REEL_MAX = 0.50       # the longest drag tried [m]
MIN_EXIT = 0.02       # a bite at least this far inside the frame [m]
PILE_STEP = 0.08      # earlier drops closer than this push the next drop along the edge by this [m]
PAST_BAND = 0.03      # a drop at least this far past the frame's edge counts as outside [m]
SWING_DEG = 85.0      # the drop within this angle of the bite around the arm's base (plan_place.py: 90 deg)
R_MAX = 0.50          # ... and within this distance of the base [m] (reached: 0.48 m at (-0.375, -0.297))
OUT_BONUS = 0.10      # a drag that ends outside the frame counts this much more [m]
QUALITY_W = 0.02      # r.score (0.5-1) adds up to this [m]: a tie-break only
# the low drag (grasp/tools/touch_plan.py --lift, plan_place.py --carry-h --drag): the fingertips stay about 4 cm over
# the table, so the rest of the tarp follows by friction. Offline 12-15: an 8 cm carry could not reach x -0.375 past
# the left edge (carry_ik), a 3 cm one could; a 0 cm one failed the 3 cm clearance of the lift → carry segment.
DRAG_LIFT = 0.04      # lift after the pinch [m]
DRAG_CARRY = 0.03     # carry pose this far above the release pose (the release is 1 cm above the grasp) [m]


def reach_drag(xy: np.ndarray, pull: np.ndarray, d_max: float = REEL_MAX, swing_deg: float = SWING_DEG,
               r_max: float = R_MAX, step: float = 0.01) -> float:
    """How far from xy along pull the arm can drag (the arm's base at the origin): the longest s <= d_max with every
    point up to it within swing_deg of xy around the base and within r_max of it."""
    xy, pull = np.asarray(xy, float), np.asarray(pull, float)
    a0 = np.arctan2(xy[1], xy[0])
    best = 0.0
    for s in np.arange(step, d_max + 1e-9, step):
        p = xy + s * pull
        da = abs((np.arctan2(p[1], p[0]) - a0 + np.pi) % (2 * np.pi) - np.pi)
        if np.degrees(da) > swing_deg or np.linalg.norm(p) > r_max:
            break
        best = float(s)
    return best


def drag_length(exit_d: float, reach: float = REEL_MAX, margin: float = REEL_MARGIN) -> float:
    """The drag from a bite exit_d inside the frame: to margin past the edge, at most what the arm can reach."""
    return float(min(exit_d + margin, reach))


def pile_edge(poly_xy: np.ndarray, side: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(a, b, n): the frame's edge whose outward normal n is closest to the direction `side` (the pile goes past it)."""
    P = np.asarray(poly_xy, float)
    c = P.mean(0)
    best = None
    for a, b in zip(P, np.roll(P, -1, axis=0)):
        e = b - a
        n = np.array([e[1], -e[0]]) / max(float(np.linalg.norm(e)), 1e-12)
        if (a - c) @ n < 0:
            n = -n                                     # outward
        if best is None or n @ side > best[2] @ side:
            best = (a, b, n)
    return best


def inside(poly_xy: np.ndarray, p: np.ndarray) -> bool:
    """p inside the polygon (even-odd rule)."""
    P = np.asarray(poly_xy, float)
    x, y, k = float(p[0]), float(p[1]), False
    for (x1, y1), (x2, y2) in zip(P, np.roll(P, -1, axis=0)):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            k = not k
    return k


def rank(cands: list, poly_xy: np.ndarray, side: np.ndarray, d_max: float = REEL_MAX,
         margin: float = REEL_MARGIN) -> tuple[list, np.ndarray]:
    """(candidates inside the frame, best bite for reeling first; the drag direction n = the pile edge's outward
    normal). Candidates are grasp.sheet_ridge.Ridge (folds and flat spots); each kept one gets r.exit_d (metres to
    the pile edge along n), r.drag (the drag planned), r.out (it ends past the edge) and a "reel: ..." note."""
    a, _, n = pile_edge(poly_xy, np.asarray(side, float))
    kept = []
    for r in cands:
        p = np.asarray(r.xy, float)
        e = float((a - p) @ n)
        if not inside(poly_xy, p) or e < MIN_EXIT:
            continue
        r.exit_d = e
        r.drag = drag_length(e, reach_drag(p, n, d_max), margin)
        r.out = r.drag - e >= PAST_BAND
        r.notes = [m for m in r.notes if not m.startswith("reel:")] + [f"reel: exit {100 * e:.0f} cm, drag {100 * r.drag:.0f} cm, "
                                   + ("ends outside" if r.out else "ends inside")]
        kept.append(r)
    key = lambda r: -(r.drag + (OUT_BONUS if r.out else 0.0) + QUALITY_W * (r.score - 0.5) / 0.5)  # noqa: E731
    return sorted(kept, key=key), n


def drop_point(xy: np.ndarray, pull: np.ndarray, drag: float, exit_d: float, used: np.ndarray | None = None,
               step: float = PILE_STEP) -> tuple[np.ndarray, bool]:
    """(where the bite goes [base x, y], ends outside the frame?): `drag` along pull; an outside drop (at least
    PAST_BAND past the edge) is moved along the edge (±step, ±2 step, ...) to the first spot at least `step` from
    every earlier drop in `used`."""
    xy, pull = np.asarray(xy, float), np.asarray(pull, float)
    p = xy + drag * pull
    if drag - exit_d < PAST_BAND:
        return p, False
    used = np.zeros((0, 2)) if used is None or not len(used) else np.asarray(used, float).reshape(-1, 2)
    side = np.array([-pull[1], pull[0]])
    for k in (0, 1, -1, 2, -2, 3, -3):
        q = p + k * step * side
        if not len(used) or np.linalg.norm(used - q, axis=1).min() >= step - 1e-9:
            return q, True
    return p, True
