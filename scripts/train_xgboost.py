"""Phase 2: the simple model everything else must beat.

    python scripts/train_xgboost.py

Reads data/, writes models/ and results/. The locked test matches are never read.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from football_value import evaluate as ev  # noqa: E402
from football_value.features import COLUMNS, POSITION_NAMES, position_features, state_features  # noqa: E402

TARGETS = ("scores", "concedes")
PARAMS = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
              max_depth=6, eta=0.1, min_child_weight=50, subsample=0.8,
              colsample_bytree=0.8, max_bin=128, seed=7)
HELD_OUT_LEAGUE = (2, 27)  # Premier League 2015/16: valued by models that never saw it


def bucket(ids, n, salt):
    return np.array([int(hashlib.md5(f"{salt}{i}".encode()).hexdigest(), 16) % n for i in ids])


def load(data):
    m = pd.read_parquet(data / "matches.parquet")
    use = m[m.split != "test"]
    parts = []
    for (c, s), g in use.groupby(["competition_id", "season_id"]):
        a = pd.read_parquet(data / "actions" / f"{c}_{s}.parquet", columns=COLUMNS)
        a = a[a.match_id.isin(g.match_id)].reset_index(drop=True)
        X, names, kinds = state_features(a, g.gender.iloc[0] == "female", bool(g.international.iloc[0]))
        k = a[["match_id", "action_id", "scores", "concedes"]].copy()
        k["goal"] = a.home_goal | a.away_goal
        parts.append((X, k))
    X = np.concatenate([p[0] for p in parts])
    k = pd.concat([p[1] for p in parts], ignore_index=True)
    info = use.set_index("match_id")
    for c in ("split", "international", "gender", "competition_id", "season_id", "n_frames"):
        k[c] = k.match_id.map(info[c])
    k["tune"] = k.match_id.map(dict(zip(info.index, bucket(info.index, 10, "tune") == 0)))
    return X, k, names, kinds


def fit(X, y, names, kinds, fit_rows, tune_rows, device, rounds=800):
    d = xgb.QuantileDMatrix(X[fit_rows], y[fit_rows], feature_names=names, feature_types=kinds,
                            enable_categorical=True, max_bin=PARAMS["max_bin"])
    t = xgb.QuantileDMatrix(X[tune_rows], y[tune_rows], feature_names=names, feature_types=kinds,
                            enable_categorical=True, ref=d, max_bin=PARAMS["max_bin"])
    b = xgb.train(dict(PARAMS, device=device), d, rounds, evals=[(t, "tune")],
                  early_stopping_rounds=25, verbose_eval=False)
    return b[: b.best_iteration + 1]


def predict(b, X):
    return b.inplace_predict(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", default="cpu", help="cuda on a Colab GPU")
    a = ap.parse_args()
    Path("models").mkdir(exist_ok=True); Path("results").mkdir(exist_ok=True)
    t0 = time.time()
    say = lambda *s: print(f"[{time.time()-t0:5.0f}s]", *s, flush=True)

    X, k, names, kinds = load(Path(a.data))
    say("loaded", X.shape)
    play = ~k.goal.to_numpy()                 # a goal needs no prediction
    train, val = (k.split == "train").to_numpy() & play, (k.split == "val").to_numpy() & play
    tune = k.tune.to_numpy()
    league = ((k.competition_id == HELD_OUT_LEAGUE[0]) & (k.season_id == HELD_OUT_LEAGUE[1])).to_numpy()
    out = {"features": len(names), "train_rows": int(train.sum()),
           "train_matches": int(k.match_id[train].nunique()), "val_matches": int(k.match_id[val].nunique()),
           "models": {}, "by_group": {}, "calibration": {}, "importance": {}}

    place = [names.index(c) for c in ("end_x_0", "end_y_0")]
    for target in TARGETS:
        y = k[target].to_numpy()
        base = y[train].mean()
        res = {}
        small = fit(X[:, place], y, [names[i] for i in place], ["q", "q"], train & ~tune, train & tune, a.device)
        res["Ball position only"] = ev.scores(y[val], predict(small, X[val][:, place]), base)
        full = fit(X, y, names, kinds, train & ~tune, train & tune, a.device)
        p = predict(full, X[val])
        res["XGBoost, last 3 actions"] = ev.scores(y[val], p, base)
        full.save_model(f"models/xgboost_{target}.ubj")
        out["models"][target] = res
        out["calibration"][target] = ev.calibration(y[val], p)
        g = full.get_score(importance_type="total_gain")
        tot = sum(g.values())
        out["importance"][target] = {n: v / tot for n, v in sorted(g.items(), key=lambda t: -t[1])[:12]}
        kv = k[val]
        out["by_group"][target] = {
            name: ev.scores(y[val][mask], p[mask], base) for name, mask in {
                "Club": ~kv.international.to_numpy(bool), "International": kv.international.to_numpy(bool),
                "Men": (kv.gender == "male").to_numpy(), "Women": (kv.gender == "female").to_numpy()}.items()}
        say(target, {n: round(r["improvement"], 4) for n, r in res.items()}, "trees", full.num_boosted_rounds())
        rated = fit(X, y, names, kinds, train & ~tune & ~league, train & tune & ~league, a.device)
        rated.save_model(f"models/player_rating_{target}.ubj")
        say(target, "rating model done")

    # Do player positions help? Same matches, same rows, 5 folds split by match.
    frames = []
    m = pd.read_parquet(Path(a.data) / "matches.parquet")
    m = m[(m.split != "test") & (m.n_frames > 800)]
    for (c, s), g in m.groupby(["competition_id", "season_id"]):
        act = pd.read_parquet(Path(a.data) / "actions" / f"{c}_{s}.parquet",
                              columns=["match_id", "action_id", "x", "y", "end_x", "end_y"])
        pl = pd.read_parquet(Path(a.data) / "players" / f"{c}_{s}.parquet")
        frames.append(position_features(act, pl[pl.match_id.isin(g.match_id)]))
    pos = pd.concat(frames, ignore_index=True)
    idx = k[["match_id", "action_id"]].reset_index().merge(pos, on=["match_id", "action_id"])
    idx = idx[play[idx["index"]]]
    rows = idx["index"].to_numpy()
    Xe = X[rows]
    Xp = np.column_stack([Xe, idx[POSITION_NAMES].to_numpy("float32")])
    mid = idx.match_id.to_numpy()
    fold, inner = (pd.Series(mid).map(dict(zip(u, bucket(u, n, s)))).to_numpy()
                   for u, n, s in ((np.unique(mid), 5, "fold"), (np.unique(mid), 8, "inner")))
    intl = k.international.to_numpy(bool)[rows]
    out["positions"] = {"matches": int(len(np.unique(mid))), "rows": int(len(rows))}
    for target in TARGETS:
        y = k[target].to_numpy()[rows]
        pe, pp = np.zeros(len(y)), np.zeros(len(y))
        for f in range(5):
            tr, te = fold != f, fold == f
            for Z, nm, kd, store in ((Xe, names, kinds, pe),
                                     (Xp, names + POSITION_NAMES, kinds + ["q"] * len(POSITION_NAMES), pp)):
                store[te] = predict(fit(Z, y, nm, kd, tr & (inner != 0), tr & (inner == 0), a.device), Z[te])
        gain, ci = ev.paired_bootstrap(mid, ev.row_loss(y, pe), ev.row_loss(y, pp))
        r = {"without": ev.scores(y, pe, y.mean()), "with": ev.scores(y, pp, y.mean()),
             "loss_reduction": gain, "ci95": ci}
        for name, mask in (("club", ~intl), ("international", intl)):
            g, c = ev.paired_bootstrap(mid[mask], ev.row_loss(y, pe)[mask], ev.row_loss(y, pp)[mask])
            r[name] = {"loss_reduction": g, "ci95": c, "matches": int(len(np.unique(mid[mask])))}
        out["positions"][target] = r
        say("positions", target, round(gain, 4), [round(c, 4) for c in ci])
    Path("results/metrics/xgboost.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
