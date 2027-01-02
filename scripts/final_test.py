"""Phase 5: the final test, as fixed in docs/test_plan.md.

    python scripts/final_test.py --rehearse       # practice matches, to find mistakes
    python scripts/final_test.py --open-locked    # the real test, once

Every model is trained first. Only then are the test matches loaded.
"""
import argparse
import gc
import hashlib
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
from football_value import graph, transformer  # noqa: E402
from football_value.features import COLUMNS, POSITION_NAMES, state_features  # noqa: E402
from football_value.splits import LOCKED  # noqa: E402
from scripts.train_graph_network import adjust_model, margin_of, read  # noqa: E402
from scripts.train_xgboost import TARGETS, bucket, fit  # noqa: E402

OUT = Path("results/metrics/final_test.json")
BIAS_DRAWS = 5
TRANSFORMER_RUNS, GRAPH_RUNS = 3, 2


def load_actions(data, m):
    """Every action of the given matches: features, transformer arrays and keys."""
    X, arrays, keys = [], [], []
    for (c, s), g in m.groupby(["competition_id", "season_id"]):
        a = pd.read_parquet(data / "actions" / f"{c}_{s}.parquet", columns=COLUMNS)
        a = a[a.match_id.isin(g.match_id)].reset_index(drop=True)
        who = g.gender.iloc[0] == "female", bool(g.international.iloc[0])
        x, names, kinds = state_features(a, *who)
        X.append(x)
        arrays.append(transformer.action_arrays(a, *who))
        keys.append(a[["match_id", "scores", "concedes"]].assign(
            play=~(a.home_goal | a.away_goal), women=who[0], international=who[1]))
    arrays = {n: np.concatenate([q[n] for q in arrays]) for n in arrays[0]}
    return np.concatenate(X), arrays, pd.concat(keys, ignore_index=True), names, kinds


def chance(models, X):
    return np.column_stack([b.inplace_predict(X) for b in models]).astype("float64")


def boosters(X, Y, names, kinds, rows, tune, device):
    out = []
    for i in range(2):
        b = fit(X, Y[:, i], names, kinds, rows & ~tune, rows & tune, device)
        b.set_param({"device": "cpu"})
        out.append(b)
    return out


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearse", action="store_true")
    mode.add_argument("--open-locked", action="store_true")
    ap.add_argument("--data", default="data")
    ap.add_argument("--limit", type=int, help="rehearsal only: fewer learning matches")
    ap.add_argument("--epochs", type=int, help="rehearsal only: fewer passes")
    a = ap.parse_args()
    if a.open_locked and (a.limit or a.epochs):
        sys.exit("The real test runs with the settings in the plan.")
    if a.open_locked and OUT.exists():
        sys.exit(f"{OUT} exists: the locked matches have already been used.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.open_locked and device.type != "cuda":
        sys.exit("The real test needs a GPU.")
    if a.open_locked:
        for f in ("matches", "actions", "players", "views"):
            assert (Path(a.data) / f).exists() or (Path(a.data) / f"{f}.parquet").exists(), f"missing {f}"
    t0 = time.time()

    def say(*s):
        print(f"[{time.time() - t0:5.0f}s]", *s, flush=True)

    data = Path(a.data)
    m = pd.read_parquet(data / "matches.parquet")
    learn = m[m.split == "train"]
    with360 = m[(m.n_frames > 800) & (m.split.isin(["train"] if a.rehearse else ["train", "val"]))]
    if a.limit:
        learn = learn[learn.match_id.isin(learn.sample(a.limit, random_state=1).match_id)]
        with360 = with360.sample(max(a.limit // 6, 12), random_state=1)
    assert not (set(learn.match_id) | set(with360.match_id)) & set(m[m.split == "test"].match_id)
    passes = dict(epochs=a.epochs or 10)

    # ---------------------------------------------------------------- 1. learn
    X, arrays, k, names, kinds = load_actions(data, learn)
    Y, play = k[list(TARGETS)].to_numpy(), k.play.to_numpy(bool)
    ids = k.match_id.unique()
    tune = k.match_id.map(dict(zip(ids, bucket(ids, 10, "tune") == 0))).to_numpy(bool)
    average = Y[play].mean(0)
    say(f"{len(ids):,} learning matches, {play.sum():,} actions")

    place = [names.index(c) for c in ("end_x_0", "end_y_0")]
    ball = boosters(X[:, place], Y, ["end_x_0", "end_y_0"], ["q", "q"], play, tune, device.type)
    simple = []
    for t in TARGETS:
        b = xgb.Booster(); b.load_model(f"models/xgboost_{t}.ubj")
        assert b.feature_names == names
        simple.append(b)
    say("ball position and simple models ready")

    men = play & ~k.women.to_numpy(bool)
    intl = k.international.to_numpy(bool)
    intl_ids, club_ids = (np.unique(k.match_id[men & w]) for w in (intl, ~intl))
    size = min(len(intl_ids), len(club_ids))
    mid = k.match_id.to_numpy()

    def men_model(chosen):
        return boosters(X, Y, names, kinds, men & np.isin(mid, chosen), tune, device.type)

    bias_intl = [men_model(np.random.default_rng(0).choice(intl_ids, size, replace=False))]
    bias_club = [men_model(np.random.default_rng(d).choice(club_ids, size, replace=False)) for d in range(BIAS_DRAWS)]
    say(f"bias models ready, {size} men's matches each")
    del X
    gc.collect()

    w = transformer.Windows(arrays, device)
    readers = []
    for s in range(TRANSFORMER_RUNS):
        readers.append(transformer.train(w, np.flatnonzero(play & ~tune), np.flatnonzero(play & tune), 10, s, **passes))
        say(f"transformer {s + 1} of {TRANSFORMER_RUNS} ready")
    del w, arrays
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    X, k, names, kinds = read(data, learn[learn.n_frames == 0])
    ids = k.match_id.unique()
    tune = k.match_id.map(dict(zip(ids, bucket(ids, 10, "tune") == 0))).to_numpy(bool)
    everything = np.ones(len(k), bool)
    action = boosters(X, k[list(TARGETS)].to_numpy(), names, kinds, everything, tune, device.type)
    short = boosters(X, k[["short_scores", "short_concedes"]].to_numpy(), names, kinds, everything, tune, device.type)
    say(f"action model ready, from {len(ids):,} matches without positions")
    del X
    gc.collect()

    X, k, names, kinds, facts, goal, arr = read(data, with360, short)
    arr["y"] = goal
    margin = margin_of(action, X)
    u = np.unique(k.match_id)
    inner = k.match_id.map(dict(zip(u, bucket(u, 8, "inner")))).to_numpy()
    fr, tr = np.flatnonzero(inner != 0), np.flatnonzero(inner == 0)
    nf, kf = names + POSITION_NAMES, kinds + ["q"] * len(POSITION_NAMES)
    Xf = np.column_stack([X, facts])
    counts = [adjust_model(Xf, goal[:, i], margin[:, i], nf, kf, fr, tr, device.type) for i in range(2)]
    snaps, base = graph.Snapshots(arr, device), torch.as_tensor(margin, device=device)
    maps = [graph.train(snaps, base, fr, tr, seed=s, **passes, **({"pass_epochs": a.epochs} if a.epochs else {}))
            for s in range(GRAPH_RUNS)]
    say(f"position models ready, from {len(u)} matches")
    del X, Xf, snaps, base
    gc.collect()

    # ----------------------------------------------------- 2. open the test matches
    if a.open_locked:
        test = m[m.split == "test"]
        assert set(zip(test.competition_id, test.season_id)) == set(LOCKED) and len(test) == 85
    else:
        test = m[(m.split == "val") & (m.gender == "male")]
        if a.limit:
            test = test.sort_values("n_frames", ascending=False).groupby("international").head(20)
    say(f"OPENING {'THE LOCKED' if a.open_locked else 'practice'} MATCHES: {len(test)}")
    X, arrays, k, names, kinds = load_actions(data, test)
    rows = np.flatnonzero(k.play)
    y, match = k[list(TARGETS)].to_numpy()[rows], k.match_id.to_numpy()[rows]
    euro = k.international.to_numpy(bool)[rows]
    X = X[rows]
    w = transformer.Windows(arrays, device)
    every = {"Average": np.tile(average, (len(rows), 1)), "Ball position": chance(ball, X[:, place]),
             "Simple model": chance(simple, X),
             "Transformer": np.mean([transformer.predict(r, w, rows) for r in readers], 0),
             "Learned from international": np.mean([chance(b, X) for b in bias_intl], 0),
             "Learned from club": np.mean([chance(b, X) for b in bias_club], 0)}

    X, k, names, kinds, facts, _, arr = read(data, test[test.n_frames > 800], short)
    yp, matchp, europ = k[list(TARGETS)].to_numpy(), k.match_id.to_numpy(), k.international.to_numpy(bool)
    margin = margin_of(action, X)
    Xf = np.column_stack([X, facts])
    snaps, base = graph.Snapshots(arr, device), torch.as_tensor(margin, device=device)
    c = np.column_stack([counts[i](Xf, margin[:, i]) for i in range(2)])
    g = np.mean([graph.predict(r, snaps, np.arange(len(k)), base) for r in maps], 0)
    seen = {"Action model": 1 / (1 + np.exp(-margin.astype("float64"))), "Position counts": c,
            "Graph network": g, "Counts and graph": (c + g) / 2}

    # --------------------------------------------------------------- 3. answers
    def r6(v):
        return [float(f"{q:.5g}") for q in v]

    def parts(flag):
        return (("all", np.ones(len(flag), bool)), ("international", flag), ("club", ~flag))

    out = {"mode": "final" if a.open_locked else "rehearsal", "matches": [len(test), int(len(np.unique(matchp)))],
           "actions": [len(rows), len(k)], "models": {}, "compare": {}, "honest": {}}
    for group, yy, flag in ((every, y, euro), (seen, yp, europ)):
        for n, p in group.items():
            out["models"][n] = {}
            for i, t in enumerate(TARGETS):
                out["models"][n][t] = {}
                for part, f in parts(flag):
                    s = ev.scores(yy[f, i], p[f, i], average[i])
                    out["models"][n][t][part] = r6((s["log_loss"], s["improvement"], s["roc_auc"]))

    def compare(new, old, group, yy, mm, flag):
        out["compare"][f"{new} > {old}"] = {
            t: {part: r6((q := ev.paired_bootstrap(mm[f], ev.row_loss(yy[f, i], group[old][f, i]),
                                                   ev.row_loss(yy[f, i], group[new][f, i])))[:1] + tuple(q[1]))
                for part, f in parts(flag)} for i, t in enumerate(TARGETS)}

    for new, old in (("Simple model", "Ball position"), ("Transformer", "Simple model"),
                     ("Learned from international", "Learned from club"), ("Learned from club", "Learned from international")):
        compare(new, old, every, y, match, euro)
    for new, old in (("Position counts", "Action model"), ("Graph network", "Action model"),
                     ("Counts and graph", "Action model"), ("Graph network", "Position counts")):
        compare(new, old, seen, yp, matchp, europ)
    for i, t in enumerate(TARGETS):
        out["honest"][t] = {part: r6(ev.actual_over_predicted(match[f], y[f, i], every["Simple model"][f, i]))
                            for part, f in parts(euro)}
        out["honest"][t]["bins"] = [r6((b["predicted"], b["actual"], b["rows"]))
                                    for b in ev.calibration(y[:, i], every["Simple model"][:, i])]
    text = json.dumps(out, separators=(",", ":"))
    target = OUT if a.open_locked else Path("results/metrics/final_test_rehearsal.json")
    target.parent.mkdir(exist_ok=True)
    target.write_text(text)
    say("done")
    for n, r in out["models"].items():
        print(f"  {n:28s} scoring {r['scores']['all'][1]:.4f}  conceding {r['concedes']['all'][1]:.4f}")
    for n, r in out["compare"].items():
        print(f"  {n:58s}" + "  ".join(f"{r[t][q][0]:+.2%} [{r[t][q][1]:+.2%}, {r[t][q][2]:+.2%}]"
                                       for t in TARGETS for q in ("all",)))
    print("RESULT", text)
    print("CHECKSUM", hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
