"""Draw one action with every visible player."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from mplsoccer import Pitch


def draw_action(action, players, view=None, ax=None):
    pitch = Pitch(pitch_type="custom", pitch_length=105, pitch_width=68,
                  pitch_color="#2c7a50", line_color="#a9d0b8", linewidth=1.2)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6.6))
    pitch.draw(ax=ax)
    ax.invert_yaxis()  # StatsBomb counts y from the top touchline
    if view is not None and len(view):
        ax.add_patch(Polygon(np.asarray(view).reshape(-1, 2), color="white", alpha=0.13, lw=0))
    for mate, colour in ((True, "white"), (False, "#16241c")):
        p = players[players["teammate"] == mate]
        ax.scatter(p["x"], p["y"], s=150, c=colour, zorder=3)
    ax.annotate("", (action["end_x"], action["end_y"]), (action["x"], action["y"]),
                arrowprops=dict(arrowstyle="-|>", color="#ffd84d", lw=3, mutation_scale=20), zorder=4)
    return ax
