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


def outlook(a, p_score, p_concede, ahead=3):
    """How promising the situation is `ahead` actions later, from the acting team's side.

    A less noisy training target than "was there a goal?". If a goal comes first, the answer
    is that goal. `p_score` and `p_concede` must come from a model whose window is shorter by
    `ahead`, so that both parts together cover exactly the usual window.
    """
    n, idx = len(a), np.arange(len(a))
    home = a["is_home"].to_numpy(bool)
    hg, ag = a["home_goal"].to_numpy(bool), a["away_goal"].to_numpy(bool)
    match, period = a["match_id"].to_numpy(), a["period"].to_numpy()
    for_home, for_away = np.where(home, p_score, p_concede), np.where(home, p_concede, p_score)
    h, w = np.zeros(n), np.zeros(n)
    going = np.ones(n, bool)
    for j in range(ahead + 1):
        at = np.minimum(idx + j, n - 1)
        going &= (idx + j < n) & (match[at] == match) & (period[at] == period)
        goal = going & (hg | ag)[at]
        h[goal], w[goal] = hg[at][goal], ag[at][goal]
        going &= ~goal
    at = np.minimum(idx + ahead, n - 1)
    h[going], w[going] = for_home[at][going], for_away[at][going]
    return np.column_stack([np.where(home, h, w), np.where(home, w, h)]).astype("float32")
