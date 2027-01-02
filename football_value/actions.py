"""Turn raw StatsBomb events into one clean table of on-ball actions.

Every action is written from the acting team's point of view: that team always
attacks left to right on a 105 x 68 metre pitch.
"""
import numpy as np
import pandas as pd

LENGTH, WIDTH = 105.0, 68.0
SX, SY = LENGTH / 120.0, WIDTH / 80.0  # StatsBomb uses a 120 x 80 grid
MIN_CARRY = 3.0      # metres; shorter carries are noise
HORIZON = 10         # an action is linked to goals in itself and the next 9
SHOOTOUT = 5         # period number of a penalty shootout, always excluded

WON = {"Won", "Success", "Success In Play", "Success Out"}
KEEPER_SKIP = {"Shot Faced", "Goal Conceded", "Penalty Conceded"}


def _name(d, *keys):
    for k in keys:
        d = d.get(k) if d else None
    return d.get("name") if d else None


def _parse(e):
    """Return (type, success, end_location, subtype, body_part) or None to skip."""
    kind, loc = e["type"]["name"], e.get("location")
    if kind == "Pass":
        p = e["pass"]
        outcome = _name(p, "outcome")
        if outcome in ("Unknown", "Injury Clearance"):
            return None
        sub = _name(p, "type") or "Open Play"
        if sub in ("Recovery", "Interception"):
            sub = "Open Play"
        return ("cross" if p.get("cross") else "pass", outcome is None,
                p["end_location"], sub, _name(p, "body_part"))
    if kind == "Carry":
        end = e["carry"]["end_location"]
        if np.hypot((end[0] - loc[0]) * SX, (end[1] - loc[1]) * SY) < MIN_CARRY:
            return None
        return "carry", True, end, None, None
    if kind == "Shot":
        s = e["shot"]
        return ("shot", _name(s, "outcome") == "Goal", s["end_location"],
                _name(s, "type"), _name(s, "body_part"))
    if kind == "Dribble":
        return "dribble", _name(e, "dribble", "outcome") == "Complete", loc, None, None
    if kind == "Interception":
        return "interception", _name(e, "interception", "outcome") in WON, loc, None, None
    if kind == "Duel" and _name(e, "duel", "type") == "Tackle":
        return "tackle", _name(e, "duel", "outcome") in WON, loc, None, None
    if kind == "Ball Recovery":
        failed = (e.get("ball_recovery") or {}).get("recovery_failure", False)
        return "recovery", not failed, loc, None, None
    if kind == "Clearance":
        return "clearance", True, loc, None, _name(e, "clearance", "body_part")
    if kind == "Foul Committed":
        return "foul", False, loc, None, None
    if kind == "Miscontrol":
        return "miscontrol", False, loc, None, None
    if kind == "Own Goal Against":
        return "own_goal", False, loc, None, None
    if kind == "Goal Keeper":
        sub = _name(e, "goalkeeper", "type")
        if sub in KEEPER_SKIP or (sub and sub.endswith("Conceded")):
            return None
        return "keeper", True, loc, sub, None
    return None


def to_actions(events, match_id, home_id):
    """Convert one match of raw events into the action table."""
    rows = []
    for e in sorted(events, key=lambda e: e["index"]):
        if e["period"] == SHOOTOUT:
            continue
        if not e.get("location") and e["type"]["name"] != "Own Goal Against":
            continue
        parsed = _parse(e)
        if parsed is None:
            continue
        kind, ok, end, sub, body = parsed
        loc = e.get("location") or [np.nan, np.nan]
        end = end or loc
        rows.append((
            match_id, e["id"], e["period"], e["minute"] * 60 + e["second"],
            e["possession"], e["team"]["id"], e["team"]["id"] == home_id,
            (e.get("player") or {}).get("id"), (e.get("player") or {}).get("name"),
            kind, bool(ok), sub, body, e["play_pattern"]["name"],
            bool(e.get("under_pressure", False)),
            loc[0] * SX, loc[1] * SY, end[0] * SX, end[1] * SY,
        ))
    df = pd.DataFrame(rows, columns=[
        "match_id", "event_uuid", "period", "time_s", "possession", "team_id",
        "is_home", "player_id", "player", "type", "success", "subtype", "body",
        "play_pattern", "under_pressure", "x", "y", "end_x", "end_y"])
    df.insert(1, "action_id", np.arange(len(df), dtype="int32"))
    df["player_id"] = df["player_id"].astype("Int64")
    for c in ("x", "y", "end_x", "end_y"):
        df[c] = df[c].astype("float32")
    return add_labels(df)


def add_labels(df, horizon=HORIZON):
    """Add `scores` and `concedes`: does a goal follow within `horizon` actions?

    The window includes the action itself and never crosses a half.
    """
    shot_goal = ((df["type"] == "shot") & df["success"]).to_numpy()
    own_goal = (df["type"] == "own_goal").to_numpy()
    home = df["is_home"].to_numpy(dtype=bool)
    period = df["period"].to_numpy()
    home_goal = (shot_goal & home) | (own_goal & ~home)
    away_goal = (shot_goal & ~home) | (own_goal & home)

    n = len(df)
    soon_home, soon_away = np.zeros(n, bool), np.zeros(n, bool)
    for k in range(min(horizon, n)):
        same = period[: n - k] == period[k:]
        soon_home[: n - k] |= home_goal[k:] & same
        soon_away[: n - k] |= away_goal[k:] & same
    df["home_goal"], df["away_goal"] = home_goal, away_goal
    df["scores"] = np.where(home, soon_home, soon_away)
    df["concedes"] = np.where(home, soon_away, soon_home)
    return df


def to_frames(raw360, actions):
    """Attach 360 snapshots to actions.

    Returns (players, views): one row per visible player, and one row per
    action holding the outline of the visible area. Same direction as actions.
    """
    ids = dict(zip(actions["event_uuid"], actions["action_id"]))
    match_id = int(actions["match_id"].iloc[0])
    players, views = [], []
    for f in raw360:
        a = ids.get(f["event_uuid"])
        if a is None or not f.get("freeze_frame"):
            continue
        area = np.asarray(f.get("visible_area") or [], dtype="float32").reshape(-1, 2)
        views.append((match_id, a, (area * [SX, SY]).astype("float32").ravel().tolist()))
        for p in f["freeze_frame"]:
            players.append((match_id, a, p["location"][0] * SX, p["location"][1] * SY,
                            p["teammate"], p["actor"], p["keeper"]))
    players = pd.DataFrame(players, columns=[
        "match_id", "action_id", "x", "y", "teammate", "actor", "keeper"])
    players = players.astype({"action_id": "int32", "x": "float32", "y": "float32"})
    views = pd.DataFrame(views, columns=["match_id", "action_id", "visible_area"])
    return players, views.astype({"action_id": "int32"})
