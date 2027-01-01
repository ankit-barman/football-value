# Findings so far

Phase 2, 1 January 2027. The project was run in full twice, on Google Colab and on a
development machine. Small differences between runs are normal. The locked test matches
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
