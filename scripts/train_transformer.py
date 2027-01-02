"""Phase 3: does a transformer beat XGBoost?

    python scripts/train_transformer.py                  # needs a GPU for the full run

Compares, on the same validation actions:
  XGBoost with 3 actions (Phase 2), XGBoost with 10 actions, and transformers that
  read 3, 10 and 20 actions. The locked test matches are never read.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from football_value import evaluate as ev  # noqa: E402
from football_value.features import COLUMNS, state_features  # noqa: E402
from football_value.transformer import Windows, action_arrays, predict, train  # noqa: E402
from scripts.train_xgboost import TARGETS, bucket, fit  # noqa: E402

OUT = Path("results/metrics/transformer.json")


def load(data, limit):
    m = pd.read_parquet(data / "matches.parquet")
    m = m[m.split != "test"]
    if limit:
        m = m[m.match_id.isin(m.match_id.sample(limit, random_state=1))]
    arrays, keys, x3, x10 = [], [], [], []
    for (c, s), g in m.groupby(["competition_id", "season_id"]):
        a = pd.read_parquet(data / "actions" / f"{c}_{s}.parquet", columns=COLUMNS)
        a = a[a.match_id.isin(g.match_id)].reset_index(drop=True)
        who = g.gender.iloc[0] == "female", bool(g.international.iloc[0])
        arrays.append(action_arrays(a, *who))
        k = a[["match_id", "scores", "concedes"]].copy()
        k["play"] = ~(a.home_goal | a.away_goal)
        keys.append(k)
        X, names, kinds = state_features(a, *who, lags=10)
        x10.append(X)
    k = pd.concat(keys, ignore_index=True)
    info = m.set_index("match_id")
    k["val"] = k.match_id.map(info.split == "val").to_numpy(bool)
    k["international"] = k.match_id.map(info.international).to_numpy(bool)
    k["tune"] = k.match_id.map(dict(zip(info.index, bucket(info.index, 10, "tune") == 0))).to_numpy(bool)
    arrays = {n: np.concatenate([a[n] for a in arrays]) for n in arrays[0]}
    X = np.concatenate(x10)
    return arrays, k, X, names, kinds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--limit", type=int, help="use only this many matches, for a quick check")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3, help="repeats of the 10-action model")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    def say(*s):
        print(f"[{time.time() - t0:5.0f}s]", *s, flush=True)

    arrays, k, X, names, kinds = load(Path(a.data), a.limit)
    play, val, tune = (k[c].to_numpy() for c in ("play", "val", "tune"))
    fit_rows, tune_rows = np.flatnonzero(play & ~val & ~tune), np.flatnonzero(play & ~val & tune)
    val_rows = np.flatnonzero(play & val)
    Y = k[list(TARGETS)].to_numpy()
    base, y = Y[play & ~val].mean(0), Y[val_rows]
    match, intl = k.match_id.to_numpy()[val_rows], k.international.to_numpy()[val_rows]
    say(f"device {device}, {len(fit_rows):,} training actions, {len(val_rows):,} validation actions")

    preds = {}
    old = xgb.Booster(); old.load_model("models/xgboost_scores.ubj")
    cols = [names.index(n) for n in old.feature_names]
    p = []
    for t in TARGETS:
        b = xgb.Booster(); b.load_model(f"models/xgboost_{t}.ubj")
        p.append(b.inplace_predict(X[val_rows][:, cols]))
    preds["XGBoost, 3 actions"] = np.column_stack(p)
    p = []
    F, T = np.zeros(len(X), bool), np.zeros(len(X), bool)
    F[fit_rows], T[tune_rows] = True, True
    for i, t in enumerate(TARGETS):
        b = fit(X, Y[:, i], names, kinds, F, T, device.type)
        b.set_param({"device": "cpu"})
        p.append(b.inplace_predict(X[val_rows]))
        gc.collect()
    preds["XGBoost, 10 actions"] = np.column_stack(p)
    say("XGBoost with 10 actions done")
    del X
    gc.collect()

    w = Windows(arrays, device)
    Path("models").mkdir(exist_ok=True)
    out = {"val_actions": len(val_rows), "val_matches": int(len(np.unique(match))), "models": {}, "versus": {}, "calibration": {}}

    def report():
        for name, q in preds.items():
            out["models"][name] = {t: ev.scores(y[:, i], q[:, i], base[i]) for i, t in enumerate(TARGETS)}
        ref = preds["XGBoost, 3 actions"]
        for name, q in preds.items():
            out["versus"][name] = {}
            for i, t in enumerate(TARGETS):
                la, lb = ev.row_loss(y[:, i], ref[:, i]), ev.row_loss(y[:, i], q[:, i])
                r = {}
                for part, mask in (("all", np.ones(len(y), bool)), ("club", ~intl), ("international", intl)):
                    g, ci = ev.paired_bootstrap(match[mask], la[mask], lb[mask])
                    r[part] = {"loss_reduction": g, "ci95": ci}
                out["versus"][name][t] = r
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(out, indent=1))

    runs = [(10, s) for s in range(a.seeds)] + [(3, 0), (20, 0)]
    tens = []
    for length, seed in runs:
        say(f"transformer, {length} actions, seed {seed}")
        model = train(w, fit_rows, tune_rows, length, seed, a.epochs, say=say)
        q = predict(model, w, val_rows)
        name = f"Transformer, {length} actions" + (f", run {seed + 1}" if length == 10 else "")
        preds[name] = q
        out["parameters"] = sum(v.numel() for v in model.parameters())
        if length == 10:
            tens.append(q)
        if (length, seed) != (3, 0):
            torch.save({"config": model.config, "state": model.state_dict()}, f"models/transformer_{length}_run{seed + 1}.pt")
        report()
        say(name, {t: round(out["models"][name][t]["improvement"], 4) for t in TARGETS})
    preds["Transformer, average of 10-action runs"] = np.mean(tens, 0)
    best = preds["Transformer, average of 10-action runs"]
    preds["Transformer average + XGBoost 10"] = (best + preds["XGBoost, 10 actions"]) / 2
    for i, t in enumerate(TARGETS):
        out["calibration"][t] = ev.calibration(y[:, i], best[:, i])
    report()
    print()
    for name, r in out["models"].items():
        v = out["versus"][name]
        print(f"{name:42s} scoring {r['scores']['improvement']:.4f}  conceding {r['concedes']['improvement']:.4f}"
              f"   vs Phase 2: {v['scores']['all']['loss_reduction']:+.2%} {v['concedes']['all']['loss_reduction']:+.2%}")


if __name__ == "__main__":
    main()
