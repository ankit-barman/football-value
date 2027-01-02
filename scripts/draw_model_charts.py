"""Redraw the charts in results/figures from the saved results."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from football_value import charts  # noqa: E402

out = Path("results/figures"); out.mkdir(parents=True, exist_ok=True)
metrics = json.loads(Path("results/metrics/xgboost.json").read_text())
table = pd.read_csv("results/tables/player_values_pl_2015_16.csv")
for name, fig in {"model_calibration": charts.calibration(metrics), "model_vs_ball_position": charts.comparison(metrics),
                  "model_positions_first_look": charts.positions(metrics), "players_top_12": charts.players(table)}.items():
    fig.savefig(out / f"{name}.png", dpi=130)
print("Charts saved in", out)
