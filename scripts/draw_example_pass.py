"""Draw Julián Álvarez's pass before Argentina's second goal, 2022 World Cup final.

Needs: python scripts/build_data.py --only 43_106
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from football_value.plot import draw_action  # noqa: E402

MATCH, ACTION, KEY = 3869685, 568, "43_106"


def pick(table):
    d = pd.read_parquet(f"data/{table}/{KEY}.parquet")
    return d[(d.match_id == MATCH) & (d.action_id == ACTION)]


draw_action(pick("actions").iloc[0], pick("players"), pick("views").visible_area.iloc[0])
plt.savefig("example_pass.png", dpi=150, bbox_inches="tight")
print("Saved example_pass.png")
