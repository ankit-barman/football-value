import numpy as np
import pandas as pd

from football_value.features import position_features, state_features
from football_value.minutes import minutes_played
from football_value.values import action_values, outlook


def match(rows):
    """rows: (is_home, type, success, x, home_goal)"""
    n = len(rows)
    d = pd.DataFrame(rows, columns=["is_home", "type", "success", "x", "home_goal"])
    return d.assign(match_id=1, action_id=range(n), period=1, time_s=range(n), y=34.0, end_x=d.x + 5,
                    end_y=30.0, subtype=None, body=None, under_pressure=False, away_goal=False,
                    scores=False, concedes=False)


def test_opponent_history_is_turned_round():
    X, names, _ = state_features(match([(True, "pass", True, 20, False), (False, "tackle", True, 70, False)]), 0, 0)
    row = dict(zip(names, X[1]))
    assert row["x_1"] == 85 and row["end_y_1"] == 38 and row["same_team_1"] == 0
    assert np.isnan(row["x_2"]) and row["seconds_since_1"] == 1


def test_values_credit_attack_and_punish_turnovers():
    a = match([(True, "pass", True, 20, False), (True, "pass", True, 50, False),
               (False, "tackle", True, 50, False), (True, "shot", True, 95, True)])
    none = pd.DataFrame(columns=["scores", "concedes"])
    o, d = action_values(a, np.array([.02, .07, .03, 0]), np.array([.01, .02, .01, 0]), none)
    assert np.isclose(o[1], .05) and np.isclose(d[1], -.01)
    assert np.isclose(o[2], .01) and np.isclose(d[2], .06)   # stops a 7% chance, leaves 1%
    assert np.isclose(o[3], .99)                            # goal = 1 minus the chance before it


def test_position_counts():
    a = match([(True, "pass", True, 85, False)])
    p = pd.DataFrame([(1, 0, 85, 34, True, True, False), (1, 0, 95, 34, False, False, True),
                      (1, 0, 84, 36, False, False, False), (1, 0, 95, 60, False, False, False)],
                     columns=["match_id", "action_id", "x", "y", "teammate", "actor", "keeper"])
    f = position_features(a, p).iloc[0]
    assert f.opp_visible == 3 and f.opp_within_3 == 1 and f.opp_goal_side == 2 and f.opp_in_shot_cone == 1


def test_minutes_with_substitution():
    t = {"name": "A"}
    ev = [dict(type={"name": "Starting XI"}, minute=0, second=0, period=1, team=t,
               tactics={"lineup": [{"player": {"id": 1, "name": "One"}}]}),
          dict(type={"name": "Substitution"}, minute=60, second=0, period=2, team=t,
               player={"id": 1}, substitution={"replacement": {"id": 2, "name": "Two"}}),
          dict(type={"name": "Half End"}, minute=94, second=0, period=2, team=t)]
    assert minutes_played(ev) == [(1, "One", "A", 60.0), (2, "Two", "A", 34.0)]


def test_outlook_looks_ahead_turns_round_and_stops_at_goals():
    a = match([(True, "pass", True, 20, False), (False, "tackle", True, 50, False), (True, "pass", True, 50, False),
               (True, "shot", True, 95, True), (False, "pass", True, 50, False)])
    o = outlook(a, np.array([.1, .2, .3, .4, .5]), np.array([.01, .02, .03, .04, .05]), ahead=1)
    assert np.allclose(o[0], [.02, .2])      # next action is the opponent's
    assert np.allclose(o[2], [1, 0]) and np.allclose(o[3], [1, 0])
    assert np.allclose(o[4], [0, 0])         # nothing follows
