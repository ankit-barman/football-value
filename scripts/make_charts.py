"""Redraw the charts in results/figures from the saved results."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fv import charts  # noqa: E402

out = Path("results/figures"); out.mkdir(parents=True, exist_ok=True)
metrics = json.loads(Path("results/phase2_metrics.json").read_text())
table = pd.read_csv("results/player_values_pl_2015_16.csv")
for name, fig in {"calibration": charts.calibration(metrics), "comparison": charts.comparison(metrics),
                  "positions": charts.positions(metrics), "players": charts.players(table)}.items():
    fig.savefig(out / f"{name}.png", dpi=130)
print("Charts saved in", out)
