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
from football_value import stories  # noqa: E402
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
    # after scoring
    e = a.groupby(["match_id", "period"]).time_s.max()
    time, conceded = np.zeros(3), np.zeros(3)
    for (mid, p), k in g.sort_values("time_s").groupby(["match_id", "period"]):
        ts, home = k.time_s.to_numpy(), k.home_goal.to_numpy()
        for i, t0 in enumerate(ts):
            last = i + 1 == len(ts); stop = e[(mid, p)] if last else ts[i + 1]
            for j, (lo, hi) in enumerate(((0, 5), (5, 10), (10, 15))):
                time[j] += max(0, min(t0 + 60 * hi, stop) - (t0 + 60 * lo)) / 60
                conceded[j] += not last and lo * 60 < stop - t0 <= hi * 60 and home[i + 1] != home[i]
    rate = conceded / time * 90
    out["after_scoring"] = {"conceded_per_90": rate.round(3).tolist(), "goals": conceded.astype(int).tolist(), "minutes": time.round().tolist()}
    save(stories.columns(["First 5 minutes", "5 to 10 minutes", "10 to 15 minutes"], rate.tolist(), "You are not at your weakest after scoring",
                         "How often the team that just scored concedes next, as goals per 90 minutes,\nby time since its goal.", lambda v: f"{v:.2f}", {0}), "data_after_scoring")

    # headers against feet, pressure
    d = np.hypot(105 - s.x, 34 - s.y); band = pd.cut(d, [0, 6, 9, 12, 16], labels=["Under 6 m", "6 to 9 m", "9 to 12 m", "12 to 16 m"])
    h = s.groupby([band, np.where(s.body == "Head", "Head", "Foot")], observed=True).success.agg(["mean", "size"]).unstack()
    out["headers"] = {k: {"foot": round(v[("mean", "Foot")], 4), "head": round(v[("mean", "Head")], 4)} for k, v in h.iterrows()}
    save(stories.pairs(list(h.index), h["mean"]["Foot"].tolist(), h["mean"]["Head"].tolist(), ("Foot", "Header"), "A header is a much harder chance",
                       "Shots that become goals, by distance from the middle of the goal. Penalties left out."), "data_headers")
    o = a[(a.type == "pass") & (a.subtype == "Open Play")]
    band = pd.cut(np.hypot(o.end_x - o.x, o.end_y - o.y), [0, 10, 20, 30, 40, 200], labels=["Under 10 m", "10 to 20 m", "20 to 30 m", "30 to 40 m", "Over 40 m"])
    q = o.groupby([band, o.under_pressure.astype(bool)], observed=True).success.mean().unstack()
    out["pressure"] = {k: {"free": round(v[False], 4), "pressed": round(v[True], 4)} for k, v in q.iterrows()}
    save(stories.pairs(list(q.index), q[False].tolist(), q[True].tolist(), ("Free", "Under pressure"), "Pressure costs about one pass in eight",
                       "Passes that reach a teammate, by length of the pass."), "data_pressure")

    # share of the ball against points
    t = a[a.type.isin(["pass", "cross"]) & a.success].groupby(["match_id", "team_id"]).size().rename("n").reset_index()
    t["share"] = t.n / t.groupby("match_id").n.transform("sum"); t = t.merge(m, on="match_id")
    at_home = t.team_id == t.home_id; t["team"] = np.where(at_home, t.home, t.away)
    margin = np.where(at_home, t.home_score - t.away_score, t.away_score - t.home_score)
    t["points"] = np.select([margin > 0, margin == 0], [3, 1], 0)
    t = t.groupby(["competition", "team"]).agg(share=("share", "mean"), points=("points", "sum")).reset_index()
    pl = t[t.competition == "Premier League"].set_index("team").sort_values("share", ascending=False)
    out["leicester"] = {"share": round(pl.share["Leicester City"], 4), "rank": int(pl.index.get_loc("Leicester City")) + 1, "points": int(pl.points["Leicester City"]),
                        "correlation": {k: round(v.share.corr(v.points), 2) for k, v in t.groupby("competition")}}
    save(stories.teams(pl), "data_leicester")

    # World Cups
    allm, cups = pd.read_parquet(data / "matches.parquet"), {}
    for name, comp, seas in (("Men 2018", "FIFA World Cup", "2018"), ("Men 2022", "FIFA World Cup", "2022"), ("Women 2019", "Women's World Cup", "2019"), ("Women 2023", "Women's World Cup", "2023")):
        k = allm[(allm.competition == comp) & (allm.season == seas)]
        c = pd.read_parquet(data / "actions" / f"{k.competition_id.iloc[0]}_{k.season_id.iloc[0]}.parquet"); c = c[c.period < 5]
        cups[name] = float((c.type == "foul").sum() / (c.groupby(["match_id", "period"]).time_s.agg(np.ptp).sum() / 5400))
    out["world_cup_fouls_per_90"] = {k: round(v, 2) for k, v in cups.items()}
    save(stories.rows(list(cups), list(cups.values()), "Women's World Cups have fewer fouls", "Fouls per 90 minutes, both teams together.", lambda v: f"{v:.0f}", {2, 3}), "data_world_cup_fouls")
    return out


def player_stories(data):
    a, _, _ = value_league(data)
    t = pd.read_csv("results/tables/hidden_playmakers.csv").set_index("player")
    move = a[a.success & (a.type.isin(["pass", "carry"])) & ((a.type == "carry") | (a.subtype == "Open Play"))]
    top = lambda p, n, d=move: d[d.player == p].nlargest(n, "value")
    notes = {p: f"{t.goals[p]} goals, {t.assists[p]} assists. Build-up rank {t.build_up_rank[p]}" for p in PLAYERS}
    save(stories.fingerprints({p: top(p, 30) for p in PLAYERS}, notes), "players_maps")
    p = "Gareth Barry"
    save(stories.hero(top(p, 40, move[move.type == "pass"]), t.minutes[p], t.build_up_rank[p], len(t)), "banner")
    return {p: {k: int(v) for k, v in top(p, 30).type.value_counts().items()} for p in PLAYERS}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data")
    data = Path(ap.parse_args().data)
    out = league_stories(data); out["top_30_moves"] = player_stories(data)
    Path("results/metrics/data_stories.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
