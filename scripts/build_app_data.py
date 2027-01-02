"""Writes app/players.json: each ranked player and the 12 open-play moves that raised his team's chance of scoring most."""
import json
import re
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from football_value.source import fetch  # noqa: E402
from value_players import value_league  # noqa: E402


def slug(s):
    s = unicodedata.normalize("NFKD", s.replace("ø", "o").replace("Ø", "O").replace("ł", "l")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def main():
    a, m, _ = value_league(Path("data"))
    t = pd.read_csv("results/tables/hidden_playmakers.csv")
    ids = a.drop_duplicates("player").set_index("player").player_id
    with ThreadPoolExecutor(8) as ex:
        sheets = list(ex.map(lambda i: fetch(f"lineups/{i}.json"), a.match_id.unique().tolist()))
    known = {p["player_id"]: p["player_nickname"] or p["player_name"] for s in sheets for team in s for p in team["lineup"]}
    m = m.set_index("match_id")
    move = a[a.success & ((a.type == "carry") | ((a.type == "pass") & (a.subtype == "Open Play")) | ((a.type == "cross") & (a.subtype == "Open Play")))]
    move = move[move.attack > 0]
    rows = []
    for r in t.itertuples():
        pid = ids[r.player]
        moves = []
        for q in move[move.player_id == pid].nlargest(12, "attack").itertuples():
            g = m.loc[q.match_id]
            moves.append([q.type, round(q.x, 1), round(q.y, 1), round(q.end_x, 1), round(q.end_y, 1),
                          round(100 * (q.p_score - q.attack), 1), round(100 * q.p_score, 1), int(q.time_s // 60),
                          f"{g.home} {g.home_score}–{g.away_score} {g.away}", int(q.scores)])
        rows.append(dict(id=slug(known[pid]), name=known[pid], team=r.team, min=r.minutes, goals=r.goals, assists=r.assists,
                         ga=r.goals_assists_rank, build=r.build_up_rank, v=r.build_up_per90, hidden=int(r.hidden), moves=moves))
    assert len({r["id"] for r in rows}) == len(rows), "two players share an address"
    Path("app").mkdir(exist_ok=True)
    Path("app/players.json").write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows) + "\n]\n")
    print(len(rows), "players", sum(len(r["moves"]) for r in rows), "moves")


if __name__ == "__main__":
    main()
