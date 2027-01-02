"""Phase 4: do player positions help, and does a graph network use them best?

    python scripts/train_graph_network.py          # needs a GPU for the full run

The action model is trained on matches without 360 data, so it has never seen the 335
matches used here. Every other model starts from its prediction and adjusts it. All are
scored on the same actions with five folds, split by match. The locked test matches are
never read.

Goals are too rare for 335 matches to teach a network much. So models here learn from the
outlook three actions later (see football_value/values.py), which is far less noisy. They are still
judged on real goals.
"""
import argparse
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
from football_value.actions import HORIZON, add_labels  # noqa: E402
from football_value.features import COLUMNS, POSITION_NAMES, position_features, state_features  # noqa: E402
from football_value.graph import Snapshots, predict, snapshot_arrays, train  # noqa: E402
from football_value.values import outlook  # noqa: E402
from scripts.train_xgboost import PARAMS, TARGETS, bucket, fit  # noqa: E402

OUT = Path("results/metrics/graph_network.json")
ACTIONS = "Action model"
NO_POS, COUNTS = "Adjusted on these matches, no positions", "Simple position counts"
AHEAD = 3


def read(data, m, short=None):
    """Features for a set of matches. With the short-window models: snapshots and outlooks too."""
    want_360 = short is not None
    X, keys, facts, snaps, later = [], [], [], [], []
    for (c, s), g in m.groupby(["competition_id", "season_id"]):
        a = pd.read_parquet(data / "actions" / f"{c}_{s}.parquet", columns=COLUMNS)
        a = a[a.match_id.isin(g.match_id)].reset_index(drop=True)
        x, names, kinds = state_features(a, g.gender.iloc[0] == "female", bool(g.international.iloc[0]))
        keep = ~(a.home_goal | a.away_goal).to_numpy()
        if want_360:
            pl, vw = (pd.read_parquet(data / d / f"{c}_{s}.parquet") for d in ("players", "views"))
            pl, vw = pl[pl.match_id.isin(g.match_id)], vw[vw.match_id.isin(g.match_id)]
            arr, at = snapshot_arrays(a, pl, vw)
            ok = keep[at]
            snaps.append({k: v[ok] for k, v in arr.items()})
            at = at[ok]
            later.append(outlook(a, *(b.inplace_predict(x) for b in short), AHEAD)[at])
            f = a.loc[at, ["match_id", "action_id"]].merge(position_features(a, pl), on=["match_id", "action_id"], how="left")
            facts.append(f[POSITION_NAMES].to_numpy("float32"))
        else:
            at = np.flatnonzero(keep)
        X.append(x[at])
        k = a.loc[at, ["match_id", "scores", "concedes"]]
        soon = add_labels(a.copy(), HORIZON - AHEAD).loc[at]
        keys.append(k.assign(international=bool(g.international.iloc[0]), short_scores=soon.scores, short_concedes=soon.concedes))
    X, k = np.concatenate(X), pd.concat(keys, ignore_index=True)
    if not want_360:
        return X, k, names, kinds
    return X, k, names, kinds, np.concatenate(facts), np.concatenate(later), {n: np.concatenate([q[n] for q in snaps]) for n in snaps[0]}


def margin_of(models, X):
    """The action model's predictions as log odds, one column per target."""
    return np.column_stack([b.inplace_predict(X, predict_type="margin") for b in models])


def adjust_model(X, y, margin, names, kinds, fit_rows, tune_rows, device):
    """XGBoost that starts from the action model's prediction. Returns a predict function."""
    def d(Z, lab, base, ref=None):
        return xgb.QuantileDMatrix(Z, lab, base_margin=base, feature_names=names, feature_types=kinds,
                                   enable_categorical=True, max_bin=PARAMS["max_bin"], ref=ref)
    a = d(X[fit_rows], y[fit_rows], margin[fit_rows])
    b = xgb.train(dict(PARAMS, device=device, eta=.05, max_depth=5), a, 400,
                  evals=[(d(X[tune_rows], y[tune_rows], margin[tune_rows], a), "tune")],
                  early_stopping_rounds=25, verbose_eval=False)
    return lambda Z, base: b.predict(d(Z, None, base, a), iteration_range=(0, b.best_iteration + 1))


def adjust(X, y, margin, names, kinds, fit_rows, tune_rows, test_rows, device):
    return adjust_model(X, y, margin, names, kinds, fit_rows, tune_rows, device)(X[test_rows], margin[test_rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--limit", type=int, help="matches per group, for a quick check")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--save", help="folder for progress; run again with the same folder to resume")
    a = ap.parse_args()
    save = Path(a.save) if a.save else None
    if save:
        save.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    def say(*s):
        print(f"[{time.time() - t0:5.0f}s]", *s, flush=True)

    data = Path(a.data)
    m = pd.read_parquet(data / "matches.parquet")
    m = m[m.split != "test"]
    with360 = m[m.n_frames > 800]
    without = m[(m.n_frames == 0) & (m.split == "train")]
    if a.limit:
        with360, without = with360.sample(a.limit, random_state=1), without.sample(a.limit, random_state=1)

    X, k, names, kinds = read(data, without)
    ids = k.match_id.unique()
    tune = k.match_id.map(dict(zip(ids, bucket(ids, 10, "tune") == 0))).to_numpy(bool)
    Path("models").mkdir(exist_ok=True)
    action_models, short = [], []
    for t in TARGETS:
        for name, models in ((t, action_models), (f"short_{t}", short)):
            kept = save / f"actions_only_{name}.ubj" if save else None
            if kept and kept.exists():
                b = xgb.Booster(); b.load_model(kept)
            else:
                b = fit(X, k[name].to_numpy(), names, kinds, ~tune, tune, device.type)
                if kept:
                    b.save_model(kept)
            b.set_param({"device": "cpu"}); b.save_model(f"models/actions_only_{name}.ubj")
            models.append(b)
    say(f"action model trained on {len(without):,} matches without positions")
    del X, k

    X, k, names, kinds, facts, goal, arr = read(data, with360, short)
    arr["y"] = goal                                  # what the models learn from
    margin = margin_of(action_models, X)
    Y, match, intl = k[list(TARGETS)].to_numpy(), k.match_id.to_numpy(), k.international.to_numpy(bool)
    u = np.unique(match)
    fold, inner = (k.match_id.map(dict(zip(u, bucket(u, n, s)))).to_numpy() for n, s in ((5, "fold"), (8, "inner")))
    snaps, base = Snapshots(arr, device), torch.as_tensor(margin, device=device)
    passes = arr["type"] <= 1
    say(f"average outlook {goal.mean(0).round(5).tolist()}, real rate {Y.mean(0).round(5).tolist()}")
    say(f"{len(u)} matches with positions, {len(k):,} snapshots, device {device}")

    done = np.zeros(len(k), bool)
    variants = [(f"Graph network, run {s + 1}", dict(seed=s)) for s in range(a.seeds)]
    variants += [("Graph network, no pass training", dict(seed=0, pass_epochs=0)),
                 ("Same network, players removed", dict(seed=0, players=False))]
    preds = {n: np.zeros((len(k), 2)) for n in
             [ACTIONS, NO_POS, COUNTS, *(v[0] for v in variants)]}
    preds[ACTIONS] = 1 / (1 + np.exp(-margin.astype("float64")))
    pass_p = {n: np.zeros(len(k)) for n in ("Distance only", "Start and end of the pass", "Graph network")}

    def report(final=False):
        r = np.flatnonzero(done)
        y = Y[r]
        b0 = y.mean(0)
        shown = dict(preds)
        if final:
            runs = [preds[f"Graph network, run {s + 1}"] for s in range(a.seeds)]
            shown["Graph network, average of runs"] = np.mean(runs, 0)
            shown["Graph average + position counts"] = (shown["Graph network, average of runs"] + preds[COUNTS]) / 2
        out = {"matches": int(len(np.unique(match[r]))), "actions": int(len(r)), "models": {}, "versus": {}, "passes": {}}
        for n, q in shown.items():
            out["models"][n] = {t: ev.scores(y[:, i], q[r, i], b0[i]) for i, t in enumerate(TARGETS)}
            out["versus"][n] = {}
            for ref in (ACTIONS, NO_POS, COUNTS):
                out["versus"][n][ref] = {}
                for i, t in enumerate(TARGETS):
                    la, lb = ev.row_loss(y[:, i], shown[ref][r, i]), ev.row_loss(y[:, i], q[r, i])
                    out["versus"][n][ref][t] = {
                        part: dict(zip(("loss_reduction", "ci95"), ev.paired_bootstrap(match[r][w], la[w], lb[w])))
                        for part, w in (("all", np.ones(len(r), bool)), ("club", ~intl[r]), ("international", intl[r])) if w.any()}
        rp = r[passes[r]]
        for n, q in pass_p.items():
            out["passes"][n] = ev.scores(arr["success"][rp], q[rp], arr["success"][rp].mean())
        if final:
            g = shown["Graph network, average of runs"]
            out["calibration"] = {t: ev.calibration(y[:, i], g[r, i]) for i, t in enumerate(TARGETS)}
        OUT.parent.mkdir(exist_ok=True); OUT.write_text(json.dumps(out, indent=1))
        return out

    Xf = np.column_stack([X, facts])
    nf, kf = names + POSITION_NAMES, kinds + ["q"] * len(POSITION_NAMES)
    ball = arr["ball"]
    length = np.hypot(ball[:, 2] - ball[:, 0], ball[:, 3] - ball[:, 1])[:, None]
    for f in range(a.folds):
        fr, tr, te = (np.flatnonzero(w) for w in ((fold != f) & (inner != 0), (fold != f) & (inner == 0), fold == f))
        for i, t in enumerate(TARGETS):
            for n, Z, nm, kd in ((NO_POS, X, names, kinds), (COUNTS, Xf, nf, kf)):
                preds[n][te, i] = adjust(Z, goal[:, i], margin[:, i], nm, kd, fr, tr, te, device.type)
        F, T = np.zeros(len(k), bool), np.zeros(len(k), bool)
        F[fr[passes[fr]]] = T[tr[passes[tr]]] = True
        for n, Z in (("Distance only", length), ("Start and end of the pass", np.column_stack([ball, length]))):
            b = fit(Z, arr["success"], [f"v{j}" for j in range(Z.shape[1])], ["q"] * Z.shape[1], F, T, device.type)
            b.set_param({"device": "cpu"}); pass_p[n][te] = b.inplace_predict(Z[te])
        for n, kw in variants:
            part = save / f"fold{f + 1}_{n.replace(' ', '_').replace(',', '')}.npz" if save else None
            if part and part.exists():
                z = np.load(part)
                preds[n][te] = z["value"]
                if "passes" in z:
                    pass_p["Graph network"][te] = z["passes"]
                say(f"fold {f + 1}: {n} loaded")
                continue
            keep = None
            if n == "Graph network, run 1":          # pass skill, measured before the second stage changes it
                def keep(net):
                    pass_p["Graph network"][te] = predict(net, snaps, te)
            model = train(snaps, base, fr, tr, epochs=a.epochs, after_pass=keep, **kw)
            preds[n][te] = predict(model, snaps, te, base, kw.get("players", True))
            if part:
                extra = {"passes": pass_p["Graph network"][te]} if keep else {}
                np.savez_compressed(part, value=preds[n][te].astype("float32"), **extra)
            say(f"fold {f + 1}: {n} done")
        done[te] = True
        o = report()
        for n, r in o["models"].items():
            print(f"    {n:42s} scoring {r['scores']['improvement']:.4f}  conceding {r['concedes']['improvement']:.4f}", flush=True)
    o = report(final=True)
    say("training one model on all position matches, for the next phases")
    model = train(snaps, base, np.flatnonzero(inner != 0), np.flatnonzero(inner == 0), epochs=a.epochs)
    torch.save({"config": model.config, "state": {n: v.half().cpu() for n, v in model.state_dict().items()}}, "models/graph.pt")

    print("\nPass success")
    for n, r in o["passes"].items():
        print(f"  {n:42s} improvement {r['improvement']:.4f}  AUC {r['roc_auc']:.4f}")
    print("\nScoring and conceding (loss reduction against the action model, 95% interval)")
    for n, r in o["models"].items():
        v = o["versus"][n][ACTIONS]
        w = o["versus"][n][COUNTS]
        print(f"  {n:42s} {r['scores']['improvement']:.4f} {r['concedes']['improvement']:.4f}   " + "   ".join(
            f"{v[t]['all']['loss_reduction']:+.2%} [{v[t]['all']['ci95'][0]:+.2%}, {v[t]['all']['ci95'][1]:+.2%}]" for t in TARGETS)
            + f"   vs counts {w['scores']['all']['loss_reduction']:+.2%} {w['concedes']['all']['loss_reduction']:+.2%}")


if __name__ == "__main__":
    main()
