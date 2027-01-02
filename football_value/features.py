"""Describe the state of play after each action, using it and the two before it."""
import numpy as np
import pandas as pd

from .actions import LENGTH, WIDTH

LAGS = 3
GOAL_HALF = 3.66
COLUMNS = ["match_id", "action_id", "period", "time_s", "is_home", "type", "success",
           "subtype", "body", "under_pressure", "x", "y", "end_x", "end_y",
           "home_goal", "away_goal", "scores", "concedes"]
TYPES = ["pass", "cross", "carry", "shot", "dribble", "interception", "tackle",
         "recovery", "clearance", "foul", "miscontrol", "own_goal", "keeper"]
SUBTYPES = ["Open Play", "Corner", "Free Kick", "Throw-in", "Goal Kick", "Kick Off", "Penalty"]
BODIES = ["Right Foot", "Left Foot", "Head"]


def goal_geometry(x, y):
    """Distance to the centre of goal, and how wide the goal looks (radians)."""
    dx, dy = LENGTH - x, y - WIDTH / 2
    angle = np.abs(np.arctan2(dy + GOAL_HALF, dx) - np.arctan2(dy - GOAL_HALF, dx))
    return np.hypot(dx, dy), angle


def _codes(s, names):
    c = pd.Categorical(s, categories=names).codes.astype("float32")
    c[c < 0] = np.nan
    return c


def state_features(a, gender_f, international, lags=LAGS):
    """`a` must be sorted by match and action. Returns (matrix, names, kinds).

    Actions further back than the first three are described more briefly.
    """
    cols, names, kinds = [], [], []

    def add(name, v, kind="q"):
        cols.append(np.asarray(v, dtype="float32")); names.append(name); kinds.append(kind)

    match, period = a["match_id"].to_numpy(), a["period"].to_numpy()
    home = a["is_home"].to_numpy(bool)
    time = a["time_s"].to_numpy("float32")
    kind, ok = _codes(a["type"], TYPES), a["success"].to_numpy("float32")
    xy = {c: a[c].to_numpy("float32") for c in ("x", "y", "end_x", "end_y")}
    n = len(a)

    for k in range(lags):
        src = np.arange(n) - k
        valid = src >= 0
        src = np.maximum(src, 0)
        valid &= (match[src] == match) & (period[src] == period)
        same = home[src] == home

        def lag(v):
            return np.where(valid, v[src], np.nan)

        # previous actions are turned round when the other team made them
        p = {c: np.where(same, lag(v), (LENGTH if c.endswith("x") else WIDTH) - lag(v))
             for c, v in xy.items()}
        s = f"_{k}"
        add("type" + s, lag(kind), "c")
        add("success" + s, lag(ok))
        d1, a1 = goal_geometry(p["end_x"], p["end_y"])
        if k >= LAGS:
            add("end_x" + s, p["end_x"]); add("end_y" + s, p["end_y"]); add("end_dist" + s, d1)
            add("same_team" + s, np.where(valid, same, np.nan)); add("seconds_since" + s, time - lag(time))
            continue
        for c, v in p.items():
            add(c + s, v)
        d0, a0 = goal_geometry(p["x"], p["y"])
        add("start_dist" + s, d0); add("start_angle" + s, a0)
        add("end_dist" + s, d1); add("end_angle" + s, a1)
        add("move_x" + s, p["end_x"] - p["x"]); add("move_y" + s, p["end_y"] - p["y"])
        if k:
            add("same_team" + s, np.where(valid, same, np.nan))
            add("seconds_since" + s, time - lag(time))

    add("restart_type", _codes(a["subtype"], SUBTYPES), "c")
    add("body", _codes(a["body"], BODIES), "c")
    add("under_pressure", a["under_pressure"])
    add("period", period); add("time_s", time)
    lead = (a["home_goal"].astype(int) - a["away_goal"].astype(int)).groupby(match).cumsum().to_numpy()
    add("goal_lead", np.where(home, lead, -lead))
    add("women", np.broadcast_to(gender_f, n)); add("international", np.broadcast_to(international, n))
    return np.column_stack(cols), names, kinds


POSITION_NAMES = ["opp_nearest", "opp_within_3", "opp_within_10", "mate_within_10",
                  "opp_goal_side", "opp_in_shot_cone", "opp_visible", "mate_visible",
                  "end_opp_nearest", "end_opp_within_5", "end_opp_goal_side"]


def position_features(a, players):
    """Simple facts from the 360 snapshot, one row per action that has one.

    `a` and `players` cover the same matches. Returns a DataFrame keyed by
    match_id and action_id.
    """
    q = players[~players["actor"]].merge(
        a[["match_id", "action_id", "x", "y", "end_x", "end_y"]],
        on=["match_id", "action_id"], suffixes=("", "_b"))
    opp = ~q["teammate"].to_numpy(bool)
    d = np.hypot(q.x - q.x_b, q.y - q.y_b).to_numpy()
    de = np.hypot(q.x - q.end_x, q.y - q.end_y).to_numpy()
    # inside the triangle between the ball and the two posts
    along = (q.x - q.x_b) / np.maximum(LENGTH - q.x_b, 0.1)
    mid = q.y_b + along * (WIDTH / 2 - q.y_b)
    cone = (along > 0) & (along <= 1.02) & ((q.y - mid).abs() <= along * GOAL_HALF + 0.5)
    f = pd.DataFrame({
        "match_id": q.match_id, "action_id": q.action_id,
        "opp_nearest": np.where(opp, d, np.nan), "opp_within_3": opp & (d < 3),
        "opp_within_10": opp & (d < 10), "mate_within_10": ~opp & (d < 10),
        "opp_goal_side": opp & (q.x > q.x_b), "opp_in_shot_cone": opp & cone,
        "opp_visible": opp, "mate_visible": ~opp,
        "end_opp_nearest": np.where(opp, de, np.nan), "end_opp_within_5": opp & (de < 5),
        "end_opp_goal_side": opp & (q.x > q.end_x)})
    how = {c: ("min" if c.endswith("nearest") else "sum") for c in POSITION_NAMES}
    return f.groupby(["match_id", "action_id"], as_index=False).agg(how)
