# Findings so far

Phases 2 and 3, January 2027. Phase 2 was run in full twice, on Google Colab and on a
development machine. Phase 3 was run once, on a Colab GPU. Small differences between runs are normal. The locked test matches
(Euro 2024, Bundesliga 2023/24) have not been used.

## 1. The model's percentages can be trusted

![Calibration](results/figures/calibration.png)

On 576 validation matches, predicted chances track what really happened. Actions rated
around 5.4% led to a goal 5.3% of the time. It is slightly too confident at the top:
actions rated around 22% led to a goal 19% of the time.

## 2. Recent history matters, not just where the ball is

![Comparison](results/figures/comparison.png)

| Chance of | Ball position only | Last 3 actions |
|---|---|---|
| Scoring | 8.0% better than guessing | 13.0% better |
| Conceding | 5.4% better than guessing | 13.5% better |

"Better" means lower log loss than always predicting the average. Goals are rare and
partly luck, so even a good model cannot get close to 100%. These are the scores the
transformer and GNN must beat.

## 3. Player positions help a little, so far

![Positions](results/figures/positions.png)

| Run | Scoring | Conceding |
|---|---|---|
| Google Colab | 0.37% better (0.20% to 0.55%) | 0.06% (-0.25% to 0.34%), not proven |
| Development machine | 0.56% better (0.38% to 0.75%) | 0.26% (-0.04% to 0.56%), not proven |

Eleven simple position facts reduced the scoring loss in both full runs, but the size
changed between them. The brackets are 95% intervals. They cover which matches were
sampled, not differences between training runs, so the true uncertainty is wider. Both
runs used the same 335 matches with and without positions, in five folds split by match.

The facts are simple counts, such as defenders nearby. Whether a graph network can get
more from the same snapshots is the question for Phase 4.

## 4. Riyad Mahrez comes out on top in 2015/16

![Players](results/figures/players.png)

Leicester won the league that season. These values come from a model that never saw any
Premier League 2015/16 match. Mesut Özil ranks fourth with only six goals, because most
of his value comes before the shot. Full table: `results/player_values_pl_2015_16.csv`.

## 5. Club and international football: a small gap

For scoring, the improvement was about 13% on club matches and 12% on international matches.
Most training data is club football, which may be the reason. Phase 5 tests this properly.

## 6. The transformer did not beat the simple model

![Phase 3](results/figures/phase3_models.png)

| Model | Scoring | Conceding |
|---|---|---|
| XGBoost, 3 actions (Phase 2) | 12.97% | 13.54% |
| XGBoost, 10 actions | 12.97% | 13.54% |
| Transformer, 3 actions | 12.97% | 13.52% |
| Transformer, 10 actions (three runs) | 12.40% to 12.91% | 12.84% to 13.36% |
| Transformer, 20 actions | 12.69% | 12.99% |
| Average of the three 10-action runs | 13.09% | 13.50% |
| That average combined with XGBoost | 13.18% | 13.70% |

- **No single transformer beat XGBoost.** The best one tied with it.
- **A longer history did not help either model.** Three actions seem to hold nearly all the
  useful information in this data.
- **Combining both helps slightly.** It cut the Phase 2 loss by 0.24% for scoring (95%
  interval 0.13% to 0.34%) and 0.19% for conceding (0.02% to 0.34%). That is real but small
  for the cost: four models instead of one.
- **One training run is not enough.** The three identical 10-action models differed by 0.5
  points, more than most gaps in this table.

So XGBoost stays as the action model. The transformer had about 640,000 parameters and one
set of training settings, chosen before seeing these results. A larger or better-tuned one
might do better. The next step is different information, not a longer history: where the
other players are (Phase 4).

## Limits

- **Defending is undervalued.** The data records actions on the ball, so good positioning
  and marking earn almost nothing. Do not use this to rank defenders.
- **Finishing includes luck.** A goal earns 1 minus the chance before it, so a hot streak
  raises a player's value.
- **Winning a penalty earns no direct credit.** The cost goes to the player who fouled.
- **Team strength is not removed.** Players in strong teams have more good options.

## Data source

<img src="docs/statsbomb-logo.png" alt="StatsBomb" width="320">

Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data).
