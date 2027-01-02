"""Value every action in the Premier League 2015/16 and rank its players.

Uses the rating models, which were trained without this league.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from football_value.features import COLUMNS, state_features  # noqa: E402
from football_value.minutes import minutes_played  # noqa: E402
from football_value.source import fetch  # noqa: E402
from football_value.values import action_values, restart_rates  # noqa: E402

LEAGUE, MIN_MINUTES = "2_27", 1500


def value_league(data):
    """Every action in the league with its value, plus all matches and the restart averages."""
    m = pd.read_parquet(data / "matches.parquet")
    others = m[(m.split != "test") & ~((m.competition_id == 2) & (m.season_id == 27))]
    sample = pd.concat([
        pd.read_parquet(data / "actions" / f"{c}_{s}.parquet", columns=["match_id", "subtype", "scores", "concedes"])
        .query("match_id in @g.match_id") for (c, s), g in others.groupby(["competition_id", "season_id"])])
    rates = restart_rates(sample)

    a = pd.read_parquet(data / "actions" / f"{LEAGUE}.parquet")
    X, _, _ = state_features(a[COLUMNS], 0, 0)
    p = {}
    for t in ("scores", "concedes"):
        b = xgb.Booster(); b.load_model(f"models/player_rating_{t}.ubj")
        p[t] = b.inplace_predict(X)
    a["p_score"], a["p_concede"] = p["scores"], p["concedes"]
    a["attack"], a["defence"] = action_values(a, p["scores"], p["concedes"], rates)
    a["value"] = a.attack + a.defence
    return a, m, rates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    a, m, rates = value_league(Path(ap.parse_args().data))

    ids = a.match_id.unique().tolist()
    with ThreadPoolExecutor(8) as ex:
        mins = [r for rows in ex.map(lambda i: minutes_played(fetch(f"events/{i}.json")), ids) for r in rows]
    mins = pd.DataFrame(mins, columns=["player_id", "player", "team", "minutes"])
    who = mins.groupby("player_id").agg(
        player=("player", "first"), team=("team", lambda t: t.mode()[0]), minutes=("minutes", "sum"))

    g = a.groupby("player_id")
    t = who.join(g[["value", "attack", "defence"]].sum())
    t["goals"] = a[(a.type == "shot") & a.success].groupby("player_id").size()
    t["non_shot"] = a[a.type != "shot"].groupby("player_id")["value"].sum()
    t = t.fillna({"goals": 0, "non_shot": 0, "value": 0, "attack": 0, "defence": 0})
    for c in ("value", "attack", "defence", "non_shot", "goals"):
        t[c + "_per90"] = t[c] / t.minutes * 90
    t = t[t.minutes >= MIN_MINUTES].sort_values("value_per90", ascending=False).round(3)
    t["goals"] = t.goals.astype(int); t["minutes"] = t.minutes.round().astype(int)
    t.to_csv("results/tables/player_values_pl_2015_16.csv", index=False)

    by_type = a.groupby("type").agg(actions=("value", "size"), average=("value", "mean"))
    by_type["success"] = a[a.success].groupby("type")["value"].mean()
    by_type["failure"] = a[~a.success].groupby("type")["value"].mean()
    passes = a[a.type.isin(["pass", "cross"]) & a.success & (a.subtype == "Open Play")].nlargest(8, "value")
    names = m.set_index("match_id")
    Path("results/metrics/action_values.json").write_text(json.dumps({
        "restart_rates": rates.round(4).to_dict("index"), "by_type": by_type.round(5).to_dict("index"),
        "players": len(t), "goal_rank_correlation": float(t.value_per90.corr(t.goals_per90, method="spearman")),
        "best_passes": [{"match": f"{names.home[r.match_id]} {names.home_score[r.match_id]}-{names.away_score[r.match_id]} {names.away[r.match_id]}",
                         "minute": int(r.time_s // 60), "player": r.player, "value": round(r.value, 3)}
                        for r in passes.itertuples()]}, indent=1, ensure_ascii=False))
    print(t.head(15)[["player", "team", "minutes", "goals", "value_per90", "attack_per90", "defence_per90"]].to_string(index=False))
    print(t.sort_values("non_shot_per90", ascending=False).head(12)[["player", "team", "goals", "non_shot_per90"]].to_string(index=False))


if __name__ == "__main__":
    main()
