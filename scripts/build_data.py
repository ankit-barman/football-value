"""Phase 1: build the whole dataset.

    python scripts/build_data.py                  # everything
    python scripts/build_data.py --only 43_106    # one competition_season

Raw files are never saved. Finished seasons are skipped, so it can be resumed.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from football_value.actions import to_actions, to_frames  # noqa: E402
from football_value.source import all_matches, fetch  # noqa: E402
from football_value.splits import split_of  # noqa: E402


def one_match(m):
    mid = m["match_id"]
    acts = to_actions(fetch(f"events/{mid}.json"), mid, m["home_id"])
    players = views = None
    note = ""
    if m["listed_360"]:
        try:
            players, views = to_frames(fetch(f"three-sixty/{mid}.json"), acts)
        except (FileNotFoundError, ValueError) as e:
            note = f"360 unreadable: {type(e).__name__}"
    info = dict(m, n_actions=len(acts), n_frames=0 if views is None else len(views), note=note,
                goals_match=(int(acts["home_goal"].sum()) == m["home_score"]
                             and int(acts["away_goal"].sum()) == m["away_score"]),
                split=split_of(mid, m["competition_id"], m["season_id"]))
    return info, acts, players, views


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--only", help="competition_season, e.g. 43_106")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    for d in ("actions", "players", "views", "matches"):
        (out / d).mkdir(parents=True, exist_ok=True)

    groups = {}
    for m in all_matches():
        groups.setdefault(f"{m['competition_id']}_{m['season_id']}", []).append(m)
    if a.only:
        groups = {a.only: groups[a.only]}

    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for i, (key, ms) in enumerate(sorted(groups.items()), 1):
            done = out / "matches" / f"{key}.parquet"
            if done.exists():
                continue
            res = list(pool.map(one_match, ms, chunksize=2))
            for name, k in (("actions", 1), ("players", 2), ("views", 3)):
                parts = [r[k] for r in res if r[k] is not None and len(r[k])]
                if parts:
                    pd.concat(parts, ignore_index=True).to_parquet(
                        out / name / f"{key}.parquet", compression="zstd", index=False)
            pd.DataFrame([r[0] for r in res]).to_parquet(done, index=False)  # written last
            print(f"[{i}/{len(groups)}] {key}: {len(ms)} matches, {time.time()-t0:.0f}s", flush=True)
    files = sorted((out / "matches").glob("*_*.parquet"))
    pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).to_parquet(
        out / "matches.parquet", index=False)


if __name__ == "__main__":
    main()
