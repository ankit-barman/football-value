import pandas as pd

from football_value.actions import add_labels, to_actions, to_frames
from football_value.splits import split_of


def table(rows):
    return pd.DataFrame(rows, columns=["type", "success", "is_home", "period"])


def test_goal_credits_both_sides():
    d = add_labels(table([("pass", True, True, 1), ("tackle", True, False, 1), ("shot", True, True, 1)]))
    assert d["scores"].tolist() == [True, False, True]
    assert d["concedes"].tolist() == [False, True, False]


def test_own_goal_counts_for_opponent():
    d = add_labels(table([("cross", True, True, 1), ("own_goal", False, False, 1)]))
    assert d["home_goal"].sum() == 1 and d["scores"][0] and d["concedes"][1]


def test_window_is_ten_actions_including_itself():
    d = add_labels(table([("pass", True, True, 1)] * 10 + [("shot", True, True, 1)]))
    assert not d["scores"][0] and d["scores"][1]


def test_window_never_crosses_half_time():
    d = add_labels(table([("pass", True, True, 1), ("shot", True, True, 2)]))
    assert not d["scores"][0]


def ev(i, kind, period=1, team=1, loc=(60, 40), **extra):
    return dict(id=f"e{i}", index=i, period=period, minute=1, second=i, possession=1,
                team={"id": team}, player={"id": 9, "name": "P"}, location=list(loc),
                type={"name": kind}, play_pattern={"name": "Regular Play"}, **extra)


def test_conversion_scales_filters_and_skips_shootout():
    goal = {"outcome": {"name": "Goal"}, "end_location": [120, 40, 1]}
    a = to_actions([
        ev(1, "Pass", **{"pass": {"end_location": [120, 80]}}),
        ev(2, "Carry", carry={"end_location": [61, 40]}),       # too short
        ev(3, "Shot", shot=goal),
        ev(4, "Shot", period=5, shot=goal),                     # shootout
    ], 7, 1)
    assert a["type"].tolist() == ["pass", "shot"]
    assert (a.end_x[0], a.end_y[0]) == (105, 68)
    f = [{"event_uuid": "e1", "visible_area": [0, 0, 120, 80, 0, 80],
          "freeze_frame": [{"location": [60, 40], "teammate": True, "actor": True, "keeper": False}]},
         {"event_uuid": "unknown", "freeze_frame": []}]
    p, v = to_frames(f, a)
    assert len(p) == len(v) == 1 and p.x[0] == 52.5 and v.visible_area[0][2] == 105


def test_locked_matches_are_always_test():
    assert split_of(1, 55, 282) == split_of(2, 9, 281) == "test"
    assert all(split_of(i, 2, 27) in ("train", "val") for i in range(500))
