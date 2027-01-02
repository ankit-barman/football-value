"""Charts for the data stories and the front page."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from mplsoccer import Pitch

from .charts import BLUE, GRID, INK, MUTED, ORANGE, SHORT

SOFT, GREEN, GOLD = "#c9d3dc", "#0f3d2b", "#ffd84d"


def _head(fig, title, sub):
    h = fig.get_size_inches()[1]
    fig.text(.03, 1 - .18 / h, title, fontsize=16, fontweight="bold", color=INK, va="top")
    fig.text(.03, 1 - .56 / h, sub, fontsize=10.5, color=MUTED, va="top")
    return 1 - (.72 + .17 * sub.count("\n")) / h


def _pitch(ax, colour="white", line="#9aa7b2"):
    Pitch(pitch_type="custom", pitch_length=105, pitch_width=68, pitch_color=colour,
          line_color=line, linewidth=1.1).draw(ax=ax)
    ax.invert_yaxis()


def danger(grid, spots):
    """grid: chance of a goal by zone (y, x). spots: [(x, y, chance, words)]."""
    fig, ax = plt.subplots(figsize=(9.5, 6.9))
    top = _head(fig, "Where the danger is", "Chance that the team on the ball scores within the next 10 actions, by where the ball is.\nAttacking left to right. Penalties left out.")
    _pitch(ax, line="#5d6b78")
    cmap = LinearSegmentedColormap.from_list("b", ["#f3f7fc", "#b9d5f6", BLUE, "#123f78"])
    im = ax.imshow(100 * grid, extent=(0, 105, 68, 0), cmap=cmap, vmin=0, vmax=12, interpolation="bilinear", zorder=.5, aspect="equal")
    for x, y, v, words in spots:
        dark = v > .06
        ax.text(x, y, f"{100 * v:.0f}%" if v >= .01 else f"{100 * v:.1f}%", ha="center", va="center", fontsize=15, fontweight="bold", color="white" if dark else INK, zorder=5)
        ax.text(x, y + 4, words, ha="center", va="center", fontsize=9, color="white" if dark else INK, zorder=5)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=.035, pad=.03, extend="max", ticks=[0, 3, 6, 9, 12])
    cb.ax.set_xticklabels([f"{t}%" for t in (0, 3, 6, 9, 12)]); cb.outline.set_visible(False)
    ax.set_xlim(-2, 107); ax.set_ylim(70, -2)
    fig.subplots_adjust(left=.02, right=.98, top=top, bottom=.05); return fig


def long_shots(share_shots, share_goals, rate_out, rate_in):
    fig, ax = plt.subplots(figsize=(8.5, 3.7))
    top = _head(fig, "Long shots rarely pay", f"Outside the box, 1 shot in {1 / rate_out:.0f} goes in. Inside it, 1 in {1 / rate_in:.0f}. Penalties left out.")
    for y, v, name in ((1, share_shots, "Shots"), (0, share_goals, "Goals")):
        ax.barh(y, v, .6, color=ORANGE, edgecolor="white", lw=2); ax.barh(y, 1 - v, .6, left=v, color=SOFT, edgecolor="white", lw=2)
        ax.text(v / 2, y, f"{100 * v:.0f}%", ha="center", va="center", fontsize=15, fontweight="bold", color=INK)
        ax.text(v + (1 - v) / 2, y, f"{100 * (1 - v):.0f}%", ha="center", va="center", fontsize=15, color=INK)
    ax.set_yticks([1, 0], ["Shots", "Goals"], fontsize=12); ax.set_xticks([]); ax.tick_params(length=0)
    ax.text(0, 1.42, "Outside the box", fontsize=10.5, color=INK); ax.text(1, 1.42, "Inside the box", ha="right", fontsize=10.5, color=INK)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_ylim(-.4, 1.65); fig.subplots_adjust(left=.1, right=.97, top=top, bottom=.03); return fig


def columns(labels, values, title, sub, fmt, highlight, xlabel=None):
    fig, ax = plt.subplots(figsize=(8.5, 4.9))
    top = _head(fig, title, sub)
    bars = ax.bar(labels, values, .68, color=[BLUE if i in highlight else SOFT for i in range(len(values))])
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + max(values) * .02, fmt(v), ha="center", va="bottom", fontsize=12,
                fontweight="bold" if b.get_facecolor()[:3] != (0, 0, 0) else None, color=INK)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.tick_params(length=0, labelsize=11)
    ax.set_ylim(0, max(values) * 1.12)
    if xlabel: ax.set_xlabel(xlabel)
    fig.subplots_adjust(left=.03, right=.97, top=top, bottom=.15 if xlabel else .1); return fig


def rows(labels, values, title, sub, fmt, highlight):
    fig, ax = plt.subplots(figsize=(8.5, 1.3 + .55 * len(labels)))
    top = _head(fig, title, sub); y = np.arange(len(labels))[::-1]
    ax.barh(y, values, .62, color=[BLUE if i in highlight else SOFT for i in range(len(values))])
    for a, v in zip(y, values): ax.text(v + max(values) * .012, a, fmt(v), va="center", fontsize=12, fontweight="bold", color=INK)
    ax.set_yticks(y, labels, fontsize=11); ax.set_xticks([]); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlim(0, max(values) * 1.12); fig.subplots_adjust(left=.27, right=.97, top=top, bottom=.03); return fig


def _arrows(ax, d, colours, lw=1.6):
    for r in d.itertuples():
        ax.annotate("", (r.end_x, r.end_y), (r.x, r.y), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=colours[r.type == "carry"], lw=lw, mutation_scale=10, shrinkA=0, shrinkB=0, alpha=.9))


def fingerprints(moves, notes):
    """moves: {player: most valuable passes and runs}."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.7))
    top = _head(fig, "How the hidden playmakers do it", "Each player's 30 most valuable passes and runs of 2015/16. Attacking left to right.")
    for ax, (p, d) in zip(axes.flat, moves.items()):
        _pitch(ax, "#f7f9fb", "#b3bec8"); _arrows(ax, d, (BLUE, ORANGE))
        ax.set_title(f"{SHORT.get(p, p)}   ", loc="left", fontsize=13, fontweight="bold", color=INK, pad=5)
        ax.text(1, 1.02, notes[p], transform=ax.transAxes, ha="right", fontsize=10, color=MUTED)
    for x, c, n in ((.79, BLUE, "Pass"), (.88, ORANGE, "Run with ball")):
        fig.text(x - .005, top + .012, "→", color=c, fontsize=17, ha="right", va="center"); fig.text(x, top + .012, n, color=INK, fontsize=10.5, va="center")
    fig.subplots_adjust(left=.02, right=.98, top=top - .06, bottom=.01, hspace=.17, wspace=.04); return fig


def hero(d, minutes, rank, n):
    fig = plt.figure(figsize=(12.8, 5.4), facecolor=GREEN)
    ax = fig.add_axes((.42, .03, .57, .94)); _pitch(ax, GREEN, "#4f7f69"); _arrows(ax, d, (GOLD, GOLD), 1.8)
    t = lambda y, s, size, **k: fig.text(.035, y, s, fontsize=size, color=k.pop("color", "white"), va="top", **k)
    t(.92, "GARETH BARRY, EVERTON, 2015/16", 11, color="#b9d3c5")
    t(.83, "0 goals.", 36, fontweight="bold"); t(.68, "0 assists.", 36, fontweight="bold")
    t(.52, f"{rank}th in the league\nfor build-up play.", 27, fontweight="bold", color=GOLD, linespacing=1.15)
    t(.23, f"Out of {n} players, according to my model.\nThese are his 40 most valuable passes.", 11.5, color="#dce9e2", linespacing=1.5)
    return fig


def pairs(labels, first, second, names, title, sub):
    """Two bars for each label."""
    fig, ax = plt.subplots(figsize=(8.5, 4.9))
    top = _head(fig, title, sub); x = np.arange(len(labels))
    for off, v, c, n in ((-.2, first, SOFT, names[0]), (.2, second, BLUE, names[1])):
        ax.bar(x + off, v, .37, color=c, label=n)
        for a, q in zip(x + off, v): ax.text(a, q + .012 * max(first), f"{100 * q:.0f}%", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=INK)
    ax.set_xticks(x, labels, fontsize=11); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.tick_params(length=0)
    ax.set_ylim(0, 1.1 * max(first)); fig.legend(frameon=False, ncols=2, loc="upper right", bbox_to_anchor=(.985, .995))
    fig.subplots_adjust(left=.03, right=.97, top=top, bottom=.09); return fig


def teams(t):
    """Share of completed passes against league points."""
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    top = _head(fig, "Leicester won the league without the ball", "Premier League 2015/16. Each dot is a team.")
    hot = t.index == "Leicester City"
    ax.scatter(100 * t.share[~hot], t.points[~hot], s=70, color="#aebac5", edgecolor="white", zorder=3)
    ax.scatter(100 * t.share[hot], t.points[hot], s=140, color=BLUE, edgecolor="white", zorder=4)
    for n, dx, dy, ha in (("Leicester City", 11, -4, "left"), ("Arsenal", 8, 3, "left"), ("Manchester United", 9, -9, "left"),
                          ("Chelsea", 9, -4, "left"), ("West Bromwich Albion", 9, -4, "left"), ("Aston Villa", 9, -4, "left")):
        ax.annotate(n, (100 * t.share[n], t.points[n]), (dx, dy), textcoords="offset points", ha=ha, fontsize=10.5, fontweight="bold" if n.startswith("Lei") else None, color=INK)
    ax.set_xlim(35, 68); ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.set_xlabel("Share of a match's completed passes (%)"); ax.set_ylabel("Points")
    fig.subplots_adjust(left=.09, right=.97, top=top, bottom=.12); return fig
