"""Phase 1 check: is the dataset complete and correct?"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

d = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
m = pd.read_parquet(d / "matches.parquet")
print(f"matches {len(m):,} (unique {m.match_id.nunique():,}), actions {m.n_actions.sum():,}")
print(f"final score reproduced: {m.goals_match.sum():,} of {len(m):,}")
print(m[~m.goals_match][["match_id", "competition", "season", "home", "away", "home_score", "away_score"]].to_string())
print(f"360 listed {m.listed_360.sum()}, usable {(m.n_frames > 0).sum()}, snapshots {m.n_frames.sum():,}")
print(m[m.listed_360 & ((m.note != "") | (m.n_frames < 800))][["match_id", "competition", "home", "away", "n_actions", "n_frames", "note"]].to_string())
print(m.groupby(["split", "international"]).agg(matches=("match_id", "size"), with_360=("n_frames", lambda s: (s > 0).sum())))

n = sc = cc = 0
shot_x, gap, types, dup = [], [], {}, 0
for f in sorted((d / "actions").glob("*.parquet")):
    a = pd.read_parquet(f, columns=["match_id", "action_id", "event_uuid", "type", "x", "y", "scores", "concedes"])
    n += len(a); sc += a.scores.sum(); cc += a.concedes.sum()
    dup += a.event_uuid.duplicated().sum()
    shot_x.append(a.loc[a.type == "shot", "x"])
    for k, v in a.type.value_counts().items():
        types[k] = types.get(k, 0) + v
    p = d / "players" / f.name
    if p.exists():
        q = pd.read_parquet(p)
        j = q[q.actor].merge(a, on=["match_id", "action_id"], suffixes=("_p", ""))
        gap.append(np.hypot(j.x - j.x_p, j.y - j.y_p))
        per = q.groupby(["match_id", "action_id"]).size()
        print(f"  {f.stem}: {len(per):,} snapshots, {per.mean():.1f} visible players")
gap, shot_x = pd.concat(gap), pd.concat(shot_x)
print(f"scores soon {sc/n:.2%}, concedes soon {cc/n:.2%}, duplicate ids {dup}")
print(f"shots: median {105-shot_x.median():.1f} m from goal line, in attacking half {(shot_x>52.5).mean():.1%}")
print(f"player-on-ball position vs action position: median gap {gap.median():.2f} m, within 1 m {(gap<1).mean():.1%}")
print(dict(sorted(types.items(), key=lambda t: -t[1])))
