"""Turn predicted chances into a value for every action."""
import numpy as np

RESTARTS = ["Corner", "Free Kick", "Throw-in", "Goal Kick", "Kick Off", "Penalty"]


def restart_rates(a):
    """Average chance to score and concede after each kind of restart."""
    return a[a["subtype"].isin(RESTARTS)].groupby("subtype")[["scores", "concedes"]].mean()


def action_values(a, p_score, p_concede, rates):
    """value = rise in the chance to score, minus rise in the chance to concede.

    The chance *before* an action is the chance after the previous one, seen from
    the acting team's side. After a stoppage it is the average for that restart.
    """
    home = a["is_home"].to_numpy(bool)
    hg, ag = a["home_goal"].to_numpy(bool), a["away_goal"].to_numpy(bool)
    goal_for, goal_against = np.where(home, hg, ag), np.where(home, ag, hg)
    ps = np.where(goal_for, 1.0, np.where(goal_against, 0.0, p_score))
    pc = np.where(goal_against, 1.0, np.where(goal_for, 0.0, p_concede))

    prev = np.maximum(np.arange(len(a)) - 1, 0)
    linked = ((a["match_id"].to_numpy()[prev] == a["match_id"].to_numpy())
              & (a["period"].to_numpy()[prev] == a["period"].to_numpy())
              & ~(goal_for | goal_against)[prev])
    linked[0] = False
    same = home[prev] == home
    before_s = np.where(linked, np.where(same, ps[prev], pc[prev]), 0.0)
    before_c = np.where(linked, np.where(same, pc[prev], ps[prev]), 0.0)
    sub = a["subtype"].astype(object)
    for name, r in rates.iterrows():
        hit = (sub == name).to_numpy()
        before_s[hit], before_c[hit] = r["scores"], r["concedes"]
    return ps - before_s, before_c - pc
