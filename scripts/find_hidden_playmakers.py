"""Who moves their team towards goal without it showing in goals or assists?

Premier League 2015/16. Needs results/tables/player_values_pl_2015_16.csv from value_players.py.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from football_value import charts  # noqa: E402
from football_value.minutes import minutes_played  # noqa: E402
from football_value.source import fetch  # noqa: E402
from value_players import value_league  # noqa: E402

TOP = 20                    # "hidden" players must be in the top 20 for build-up play
MOVE = (3754115, 1066)      # Fàbregas, Chelsea 2-0 Aston Villa, 59 minutes
RESTARTS = ["Corner", "Free Kick", "Goal Kick", "Kick Off", "Penalty", "Throw-in"]


def read_match(i):
    events = fetch(f"events/{i}.json")
    assists = [e["player"]["id"] for e in events if e.get("pass", {}).get("goal_assist")]
    return assists, [(i, p, minutes) for p, _, _, minutes in minutes_played(events)]


def rank(s):
    return s.rank(ascending=False, method="min").astype(int)


def stability(a, minutes, players, reps=200):
    """Correlation of build-up value between two random halves of the season."""
    d = a[a.type != "shot"].groupby(["player_id", "match_id"]).value.sum().to_frame().join(
        minutes.groupby(["player_id", "match_id"]).minutes.sum(), how="outer").fillna(0).reset_index()
    d = d[d.player_id.isin(players)]
    ids, rng, out = np.sort(a.match_id.unique()), np.random.default_rng(0), []
    for _ in range(reps):
        half = d.match_id.isin(rng.choice(ids, len(ids) // 2, replace=False)).rename("half")
        q = d.groupby(["player_id", half])[["value", "minutes"]].sum().unstack()
        out.append((q.value[True] / q.minutes[True]).corr(q.value[False] / q.minutes[False]))
    return float(np.mean(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    a, m, _ = value_league(Path(ap.parse_args().data))
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(read_match, a.match_id.unique().tolist()))
    assists = pd.Series([p for r in rows for p in r[0]]).value_counts()
    minutes = pd.DataFrame([x for r in rows for x in r[1]], columns=["match_id", "player_id", "minutes"])

    t = pd.read_csv("results/tables/player_values_pl_2015_16.csv")
    t["player_id"] = t.player.map(a.drop_duplicates("player").set_index("player").player_id)
    t["assists"] = t.player_id.map(assists).fillna(0).astype(int)
    open_play = a[(a.type != "shot") & ~a.subtype.isin(RESTARTS)].groupby("player_id").value.sum()
    t["build_up_per90"] = t.non_shot_per90
    t["open_play_per90"] = (t.player_id.map(open_play) / t.minutes * 90).round(3)
    t["goals_assists_per90"] = ((t.goals + t.assists) / t.minutes * 90).round(3)
    t["build_up_rank"], t["open_play_rank"] = rank(t.build_up_per90), rank(t.open_play_per90)
    t["goals_assists_rank"] = rank(t.goals_assists_per90)
    t["places_hidden"] = t.goals_assists_rank - t.build_up_rank
    t["hidden"] = (t.build_up_rank <= TOP) & (t.places_hidden >= TOP)
    cols = ["player", "team", "minutes", "goals", "assists", "build_up_per90", "goals_assists_per90",
            "build_up_rank", "open_play_rank", "goals_assists_rank", "places_hidden", "hidden"]
    t = t.sort_values("build_up_per90", ascending=False)
    t[cols].to_csv("results/tables/hidden_playmakers.csv", index=False)
    print(t[t.hidden].sort_values("places_hidden", ascending=False)[cols].to_string(index=False))
    print(f"Season halves agree: correlation {stability(a, minutes, t.player_id):.2f}")

    charts.hidden(t).savefig("results/figures/players_hidden.png", dpi=150)
    g = a[a.match_id == MOVE[0]].sort_values("action_id")
    i = int(np.flatnonzero(g.action_id == MOVE[1])[0])
    print(g.iloc[i - 4:i + 7][["time_s", "team_id", "player", "type", "success", "x", "y", "end_x", "end_y", "p_score", "value", "scores"]].to_string())
    charts.move(g.iloc[i - 1], g.iloc[i]).savefig("results/figures/players_hidden_pass.png", dpi=150)


if __name__ == "__main__":
    main()
