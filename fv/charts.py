"""The four result charts. Each function returns a matplotlib figure."""
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
plt.rcParams.update({"figure.facecolor": "white", "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "text.color": INK, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})


def _title(ax, title, sub):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=26)
    ax.text(0, 1.025, sub, transform=ax.transAxes, color=MUTED, fontsize=10.5)


def calibration(metrics):
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    ax.plot([.0008, .6], [.0008, .6], color="#c2c2c2", lw=1.2, zorder=1)
    for key, name, colour, mark in (("scores", "Scoring", BLUE, "o"), ("concedes", "Conceding", ORANGE, "s")):
        c = metrics["calibration"][key]
        ax.plot([r["predicted"] for r in c], [r["actual"] for r in c], mark + "-", color=colour, lw=2, ms=8,
                mec="white", mew=1.5, label=name)
    ticks = [.001, .003, .01, .03, .1, .3]
    for s, lim in ((ax.set_xscale, ax.set_xticks), (ax.set_yscale, ax.set_yticks)):
        s("log"); lim(ticks, [f"{t:.1%}" if t < .01 else f"{t:.0%}" for t in ticks])
    ax.minorticks_off(); ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.set_xlabel("Chance predicted by the model"); ax.set_ylabel("How often it really happened")
    ax.legend(frameon=False, loc="upper left")
    _title(ax, "The model's percentages match reality", "Validation matches. On the grey line, prediction equals reality")
    fig.tight_layout(); return fig


def comparison(metrics):
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    names = ["Ball position only", "XGBoost, last 3 actions"]
    y = np.arange(2)
    for off, key, label, colour in ((-.19, "scores", "Scoring", BLUE), (.19, "concedes", "Conceding", ORANGE)):
        v = [metrics["models"][key][n]["improvement"] for n in names]
        ax.barh(y + off, v, .34, color=colour, label=label)
        for a, b in zip(y + off, v):
            ax.text(b + .002, a, f"{b:.1%}", va="center")
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0); ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, .5))
    _title(ax, "Recent history makes the predictions better", "Drop in log loss compared with always guessing the average")
    fig.tight_layout(); return fig


def players(table, n=12):
    t = table.head(n).iloc[::-1]
    shots = t.value_per90 - t.non_shot_per90
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    y = np.arange(len(t))
    ax.barh(y, t.non_shot_per90, .62, color=BLUE, label="Passes, carries and everything else", edgecolor="white", lw=1)
    ax.barh(y, shots.clip(lower=0), .62, left=t.non_shot_per90, color=ORANGE, label="Shots", edgecolor="white", lw=1)
    for a, v in zip(y, t.value_per90):
        ax.text(v + .008, a, f"{v:.2f}", va="center")
    ax.set_yticks(y, [f"{p}  ({c})" for p, c in zip(t.player, t.team)])
    ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.tick_params(length=0)
    fig.legend(frameon=False, loc="upper left", bbox_to_anchor=(.01, .91), ncols=2)
    fig.suptitle("Riyad Mahrez tops Leicester's title season", x=.02, ha="left", fontsize=14, fontweight="bold")
    fig.text(.02, .915, "Premier League 2015/16, value in goals per 90 minutes, at least 1,500 minutes", color=MUTED, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, .87)); return fig


def positions(metrics):
    rows = [(f"{lab}: {t}", metrics["positions"][k] if g is None else metrics["positions"][k][g], c)
            for k, lab, c in (("scores", "Scoring", BLUE), ("concedes", "Conceding", ORANGE))
            for t, g in (("all matches", None), ("club", "club"), ("international", "international"))]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.axvline(0, color="#c2c2c2", lw=1.2)
    for i, (_, r, c) in enumerate(rows):
        ax.plot([100 * q for q in r["ci95"]], [i, i], color=c, lw=2)
        ax.plot(100 * r["loss_reduction"], i, "o", color=c, ms=9, mec="white", mew=1.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.set_xlabel("Reduction in log loss (%), with 95% interval")
    _title(ax, "Player positions help a little with scoring", "Same matches with and without 360 data. Crossing zero means unproven")
    fig.tight_layout(); return fig


def ladder(metrics):
    """Phase 3: every model on the same validation actions."""
    names = sorted(metrics["models"], key=lambda n: metrics["models"][n]["scores"]["improvement"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 1.6 + .42 * len(names)), sharey=True)
    for ax, key, label in zip(axes, ("scores", "concedes"), ("Scoring", "Conceding")):
        v = [100 * metrics["models"][n][key]["improvement"] for n in names]
        colours = [BLUE if "Transformer" in n else ORANGE for n in names]
        lo = min(v) - .15 * (max(v) - min(v)) - .1
        ax.hlines(range(len(v)), lo, v, color=GRID, lw=1.5, zorder=1)
        ax.scatter(v, range(len(v)), c=colours, s=80, zorder=2, edgecolor="white", lw=1.2)
        for i, x in enumerate(v):
            ax.annotate(f"{x:.2f}%", (x, i), (8, 0), textcoords="offset points", va="center", fontsize=10)
        ax.set_xlim(lo, max(v) + .3 * (max(v) - lo)); ax.set_xticks([])
        ax.spines["bottom"].set_visible(False); ax.tick_params(length=0)
        ax.set_title(label, loc="left", fontsize=12, color=INK)
    axes[0].set_yticks(range(len(names)), names)
    h = fig.get_figheight()
    fig.suptitle("Transformer against XGBoost", x=.01, y=1 - .1 / h, va="top", ha="left", fontsize=14, fontweight="bold")
    fig.text(.01, 1 - .45 / h, "Improvement over guessing the average, on the same 576 unseen matches. "
             "Blue includes a transformer. Axes do not start at zero", color=MUTED, fontsize=10, va="top")
    fig.tight_layout(rect=(0, 0, 1, 1 - .75 / h)); return fig


def position_gain(metrics):
    """Phase 4: what each way of using positions adds to the action model."""
    v = {n: r["Action model"] for n, r in metrics["versus"].items() if n != "Action model"}
    names = sorted(v, key=lambda n: -v[n]["scores"]["all"]["loss_reduction"])
    h = 1.7 + .42 * len(names)
    fig, axes = plt.subplots(1, 2, figsize=(11, h), sharey=True)
    for ax, key, label in zip(axes, ("scores", "concedes"), ("Scoring", "Conceding")):
        ax.axvline(0, color="#c2c2c2", lw=1.2)
        for i, n in enumerate(names):
            r, c = v[n][key]["all"], BLUE if "raph" in n else ORANGE
            ax.plot([100 * q for q in r["ci95"]], [i, i], color=c, lw=2)
            ax.plot(100 * r["loss_reduction"], i, "o", color=c, ms=9, mec="white", mew=1.5)
        ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Reduction in log loss (%)"); ax.set_title(label, loc="left", fontsize=12)
    axes[0].set_yticks(range(len(names)), names); axes[0].invert_yaxis()
    fig.suptitle("What each method adds to the action model", x=.01, y=1 - .1 / h, va="top", ha="left", fontsize=14, fontweight="bold")
    fig.text(.01, 1 - .45 / h, f"{metrics['matches']} matches, five folds, 95% intervals. Blue uses the graph network. "
             "Crossing zero means unproven", color=MUTED, fontsize=10, va="top")
    fig.tight_layout(rect=(0, 0, 1, 1 - .7 / h)); return fig


def final_test(metrics):
    """Phase 5: the questions that the locked matches were asked."""
    c, h = metrics["compare"], 4.9
    fig, axes = plt.subplots(1, 2, figsize=(11, h), gridspec_kw={"width_ratios": [1.15, 1]})
    left = [("Transformer\nvs simple model", "Transformer > Simple model", "all"),
            ("Position counts\nvs action model", "Position counts > Action model", "all"),
            ("Graph network\nvs action model", "Graph network > Action model", "all"),
            ("Counts and graph\nvs action model", "Counts and graph > Action model", "all")]
    right = [("Euro 2024: learned\nfrom international", "Learned from international > Learned from club", "international"),
             ("Bundesliga: learned\nfrom club", "Learned from club > Learned from international", "club")]
    for ax, rows, title in ((axes[0], left, "Better models?"), (axes[1], right, "Better on its own kind of football?")):
        ax.axvline(0, color="#c2c2c2", lw=1.2)
        for i, (_, key, part) in enumerate(rows):
            for off, t, colour, label in ((-.13, "scores", BLUE, "Scoring"), (.13, "concedes", ORANGE, "Conceding")):
                v, lo, hi = (100 * q for q in c[key][t][part])
                ax.plot([lo, hi], [i + off] * 2, color=colour, lw=2, label=label if i == 0 else None)
                ax.plot(v, i + off, "o", color=colour, ms=9, mec="white", mew=1.5)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.set_ylim(len(rows) - .5, -.5)
        ax.tick_params(axis="y", length=0); ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
        ax.set_xlabel("Reduction in log loss (%)"); ax.set_title(title, loc="left", fontsize=12)
    fig.suptitle("The final test on 85 locked matches", x=.01, y=1 - .1 / h, va="top", ha="left", fontsize=14, fontweight="bold")
    fig.text(.01, 1 - .45 / h, "95% intervals. Crossing zero means not settled", color=MUTED, fontsize=10, va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncols=2, loc="upper right", bbox_to_anchor=(.995, 1 - .05 / h))
    fig.tight_layout(rect=(0, 0, 1, 1 - .7 / h)); return fig


SHORT = {"Francesc Fàbregas i Soler": "Fàbregas", "Oscar dos Santos Emboaba Júnior": "Oscar",
         "Pedro Eliezer Rodríguez Ledesma": "Pedro", "Sergio Leonel Agüero del Castillo": "Agüero",
         "Romelu Lukaku Menama": "Lukaku", "Willian Borges da Silva": "Willian"}


def hidden(t):
    """Build-up value against goals and assists, with the hidden playmakers picked out."""
    fig, ax = plt.subplots(figsize=(9.5, 6.6))
    stars = ["Mesut Özil", "Riyad Mahrez", "Dimitri Payet", "Sergio Leonel Agüero del Castillo",
             "Jamie Vardy", "Harry Kane", "Romelu Lukaku Menama"]
    star = t.player.isin(stars)
    ax.axhline(0, color="#c2c2c2", lw=1)
    for d, colour, size in ((t[~t.hidden & ~star], "#cfd4d8", 26), (t[star], ORANGE, 60), (t[t.hidden], BLUE, 80)):
        ax.scatter(d.goals_assists_per90, d.build_up_per90, s=size, color=colour, edgecolor="white", lw=1, zorder=3)
    nudge = {"Marc Albrighton": (-9, 3, "right"), "Leighton Baines": (-9, -10, "right"),
             "Oscar dos Santos Emboaba Júnior": (-9, -9, "right"), "Willian Borges da Silva": (9, -9, "left"),
             "Dimitri Payet": (-9, -4, "right"),
             "Pedro Eliezer Rodríguez Ledesma": (0, 9, "center"), "Manuel Lanzini": (8, -3, "left"), "Eden Hazard": (0, 9, "center")}
    for r in t[t.hidden | star].itertuples():
        dx, dy, ha = nudge.get(r.player, (9, -4, "left"))
        ax.annotate(SHORT.get(r.player, r.player.split()[-1]), (r.goals_assists_per90, r.build_up_per90), (dx, dy),
                    textcoords="offset points", ha=ha, fontsize=10, color=INK,
                    fontweight="bold" if r.hidden else "normal", zorder=4)
    ax.set_xlim(-.05, 1.07); ax.set_xlabel("Goals and assists per 90 minutes"); ax.set_ylabel("Build-up value per 90 minutes")
    ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
    fig.suptitle("The playmakers goals and assists miss", x=.02, y=.975, ha="left", fontsize=17, fontweight="bold")
    fig.text(.02, .9, "Premier League 2015/16. Blue: top 20 for build-up play, but far lower for goals and assists.\n"
             "Orange: famous names for comparison. Grey: everyone else with 1,500 minutes.",
             color=MUTED, fontsize=10.5, va="center")
    fig.tight_layout(rect=(0, 0, 1, .93)); return fig


def move(before, action):
    """One pass on the pitch, with the chance of a goal before and after it."""
    from .plot import draw_action
    import pandas as pd
    fig, ax = plt.subplots(figsize=(8, 8.4))
    draw_action(action, pd.DataFrame(columns=["teammate", "x", "y"]), ax=ax)
    ax.set_xlim(51, 107)
    old, new = f"{100 * before.p_score:.0f}%", f"{100 * action.p_score:.0f}%"
    for x, y, text, dx in ((action.x, action.y, old, -4), (action.end_x, action.end_y, new, 0)):
        ax.scatter([x], [y], s=120, color="white", zorder=5)
        ax.text(x + dx, y + (5 if dx else -4.5), text, color="white", fontsize=22, fontweight="bold", ha="center", va="center", zorder=6)
    fig.suptitle("One pass turned a small chance into a big one", x=.03, y=.975, ha="left", fontsize=17, fontweight="bold")
    fig.text(.03, .915, "Cesc Fàbregas, Chelsea v Aston Villa, 2015/16. Numbers show the chance of scoring soon.\n"
             "No goal followed, so the pass never reached the scoresheet.", color=MUTED, fontsize=10.5, va="center")
    fig.tight_layout(rect=(0, 0, 1, .92)); return fig
