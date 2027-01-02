"""Data stories: what 1,517 matches say about football, and how the hidden playmakers play.

Uses four leagues from 2015/16, where the free data has almost every match. Picking full
seasons matters: much of the rest follows one famous team. No locked test match is used.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fv import stories  # noqa: E402
from value_players import value_league  # noqa: E402

LEAGUES = {"Premier League": "2_27", "La Liga": "11_27", "Serie A": "12_27", "Ligue 1": "7_27"}
FIG = Path("results/figures")
PLAYERS = {"Gareth Barry": "Gareth Barry", "Francesc Fàbregas i Soler": "Fàbregas",
           "Eden Hazard": "Eden Hazard", "Wes Hoolahan": "Wes Hoolahan"}


def in_box(x, y):
    return (x >= 88.5) & y.between(13.84, 54.16)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=150, facecolor=fig.get_facecolor())


def league_stories(data):
    m = pd.read_parquet(data / "matches.parquet")
    a = pd.concat([pd.read_parquet(data / "actions" / f"{k}.parquet").assign(league=n) for n, k in LEAGUES.items()], ignore_index=True)
    m = m[m.match_id.isin(a.match_id.unique())]
    assert not (m.split == "test").any()
    goal = a.home_goal | a.away_goal
    out = {"matches": len(m), "actions": len(a), "goals": int(goal.sum())}

    # danger by zone
    b = a[a.type.isin(["pass", "cross", "carry", "dribble", "shot"]) & (a.subtype != "Penalty")]
    shape, box = (34, 52), [[0, 68], [0, 105]]
    hits = np.histogram2d(b.y, b.x, shape, box, weights=b.scores.astype(float))[0]
    tries = np.histogram2d(b.y, b.x, shape, box)[0]
    grid = gaussian_filter(hits, 1) / np.maximum(gaussian_filter(tries, 1), 1e-9)
    def near(x, y):
        q = b[(np.hypot(b.x - x, b.y - y) < 4)]
        return float(q.scores.mean())
    spots = [(33, 34, "own half"), (52.5, 34, "halfway"), (75, 34, "outside the box"), (95, 34, "near the spot"), (96, 7, "wide")]
    spots = [(x, y, near(x, y), w) for x, y, w in spots]
    out["danger"] = {w: round(v, 4) for _, _, v, w in spots}
    save(stories.danger(grid, spots), "data_danger_map")

    # shots from distance
    s = a[(a.type == "shot") & (a.subtype != "Penalty")]; far = ~in_box(s.x, s.y)
    out["long_shots"] = dict(shots=len(s), share_of_shots=float(far.mean()), share_of_goals=float(s[far].success.sum() / s.success.sum()),
                             scored_outside=float(s[far].success.mean()), scored_inside=float(s[~far].success.mean()))
    save(stories.long_shots(*list(out["long_shots"].values())[1:]), "data_long_shots")

    # goals by time, stoppage time kept apart
    g = a[goal]; minute = g.time_s / 60
    counts = [int(((g.period == p) & (minute >= lo) & (minute < lo + 15)).sum()) for p, lo in ((1, 0), (1, 15), (1, 30), (2, 45), (2, 60), (2, 75))]
    names = ["0–15", "15–30", "30–45", "45–60", "60–75", "75–90"]
    out["goals_by_time"] = dict(zip(names, counts)) | {"stoppage": len(g) - sum(counts)}
    save(stories.columns(names, counts, "Goals keep coming, and come faster late on",
                         f"Goals in {len(m):,} matches. The last 15 minutes bring {100 * (counts[-1] / counts[0] - 1):.0f}% more than the first 15.\nStoppage time is left out.",
                         str, {5}, "Minute"), "data_goals_by_time")

    # where the ball is won
    f = a.sort_values(["match_id", "action_id"]).groupby(["match_id", "possession"]).first()
    f = f[f.type.isin(["recovery", "tackle", "interception"])]
    zone = pd.cut(f.x, [-1, 35, 52.5, 70, 106], labels=["Own third", "Own half,\nupper part", "Just past\nhalfway", "Final third"])
    w = f.groupby(zone, observed=True).scores.agg(["mean", "size"])
    out["ball_won"] = {k.replace("\n", " "): [round(v, 4), int(n)] for k, v, n in zip(w.index, w["mean"], w["size"])}
    save(stories.columns(list(w.index), w["mean"].tolist(), "Win the ball high, and the goal is close",
                         f"Chance of scoring within 10 actions of winning the ball, by where it was won.\nThe final third is {w['mean'].iloc[-1] / w['mean'].iloc[0]:.0f} times better than your own third.",
                         lambda v: f"{100 * v:.1f}%", {3}), "data_ball_won")

    # restarts
    r = a[a.subtype.isin(["Penalty", "Corner", "Free Kick", "Throw-in"]) & a.type.isin(["pass", "cross", "shot"])]
    r = pd.concat([r[r.subtype == "Penalty"], r[r.subtype != "Penalty"]]).groupby("subtype").scores.agg(["mean", "size"])
    out["restarts"] = {k: [round(v, 4), int(n)] for k, v, n in zip(r.index, r["mean"], r["size"])}
    order = ["Corner", "Free Kick", "Throw-in"]
    save(stories.rows(["Corner", "Free kick", "Throw-in"], [r["mean"][k] for k in order], f"A corner brings a goal about 1 time in {1 / r['mean']['Corner']:.0f}",
                      f"Chance of scoring within the next 10 actions. A penalty, for scale, is {100 * r['mean']['Penalty']:.0f}%.",
                      lambda v: f"{100 * v:.1f}%", {0}), "data_restarts")

    # first goal
    q = g.sort_values(["match_id", "action_id"]).groupby("match_id").first().home_goal
    k = m.set_index("match_id").loc[q.index]
    d = np.where(q, k.home_score - k.away_score, k.away_score - k.home_score)
    out["first_goal"] = dict(matches=len(d), win=float((d > 0).mean()), draw=float((d == 0).mean()), loss=float((d < 0).mean()))
    save(stories.rows(["Win", "Draw", "Lose"], [out["first_goal"][x] for x in ("win", "draw", "loss")], "Score first and you usually win",
                      f"What happened to the team that scored first, in {len(d):,} matches with a goal.", lambda v: f"{100 * v:.0f}%", {0}), "data_first_goal")

    # league styles
    n = a.groupby("league").match_id.nunique()
    st = pd.DataFrame({t: a[a.type == t].groupby("league").size() / n for t in ("foul", "dribble")}).round(1)
    out["styles"] = st.to_dict("index"); fo = st.foul.sort_values(ascending=False)
    save(stories.rows(list(fo.index), fo.tolist(), "Serie A had the most fouls, the Premier League the fewest", "Fouls per match, 2015/16.", lambda v: f"{v:.0f}", {0}), "data_fouls")
    return out


def player_stories(data):
    a, _, _ = value_league(data)
    t = pd.read_csv("results/hidden_playmakers.csv").set_index("player")
    move = a[a.success & (a.type.isin(["pass", "carry"])) & ((a.type == "carry") | (a.subtype == "Open Play"))]
    top = lambda p, n, d=move: d[d.player == p].nlargest(n, "value")
    notes = {p: f"{t.goals[p]} goals, {t.assists[p]} assists. Build-up rank {t.build_up_rank[p]}" for p in PLAYERS}
    save(stories.fingerprints({p: top(p, 30) for p in PLAYERS}, notes), "player_maps")
    p = "Gareth Barry"
    save(stories.hero(top(p, 40, move[move.type == "pass"]), t.minutes[p], t.build_up_rank[p], len(t)), "hero")
    return {p: {k: int(v) for k, v in top(p, 30).type.value_counts().items()} for p in PLAYERS}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data")
    data = Path(ap.parse_args().data)
    out = league_stories(data); out["top_30_moves"] = player_stories(data)
    Path("results/data_stories.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
