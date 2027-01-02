# How I tested the models

The detail behind [the findings](findings.md), in the order the work was done.

Phases 2 to 5, January 2027. Phase 2 was run in full twice, on Google Colab and on a
development machine. Phase 3 was run once, on a Colab GPU. Phase 4's final run was on a
Kaggle GPU. Small differences between runs are normal. The locked test matches
(Euro 2024, Bundesliga 2023/24) were used once, for section 8. Sections 1 to 7 were written
before that.

## 1. The model's percentages can be trusted

![Calibration](../results/figures/model_calibration.png)

On 576 validation matches, predicted chances track what really happened. Actions rated
around 5.4% led to a goal 5.3% of the time. It is slightly too confident at the top:
actions rated around 22% led to a goal 19% of the time.

## 2. Recent history matters, not just where the ball is

![Comparison](../results/figures/model_vs_ball_position.png)

| Chance of | Ball position only | Last 3 actions |
|---|---|---|
| Scoring | 8.0% better than guessing | 13.0% better |
| Conceding | 5.4% better than guessing | 13.5% better |

"Better" means lower log loss than always predicting the average. Goals are rare and
partly luck, so even a good model cannot get close to 100%. These are the scores the
transformer and GNN must beat.

## 3. Player positions help a little, so far

![Positions](../results/figures/model_positions_first_look.png)

| Run | Scoring | Conceding |
|---|---|---|
| Google Colab | 0.37% better (0.20% to 0.55%) | 0.06% (-0.25% to 0.34%), not proven |
| Development machine | 0.56% better (0.38% to 0.75%) | 0.26% (-0.04% to 0.56%), not proven |

Eleven simple position facts reduced the scoring loss in both full runs, but the size
changed between them. The brackets are 95% intervals. They cover which matches were
sampled, not differences between training runs, so the true uncertainty is wider. Both
runs used the same 335 matches with and without positions, in five folds split by match.

The facts are simple counts, such as defenders nearby. Section 7
tests whether a graph network can get more from the same snapshots.

## 4. Riyad Mahrez comes out on top in 2015/16

![Players](../results/figures/players_top_12.png)

Leicester won the league that season. These values come from a model that never saw any
Premier League 2015/16 match. Mesut Özil ranks fourth with only six goals, because most
of his value comes before the shot. He also had 19 assists. Full table: `results/tables/player_values_pl_2015_16.csv`.

## 5. Club and international football: a small gap

For scoring, the improvement was about 13% on club matches and 12% on international matches.
Most training data is club football, which may be the reason. Section 8 tests this properly.

## 6. The transformer did not beat the simple model

![Phase 3](../results/figures/model_transformer.png)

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

## 7. Player positions help a little, and simple counts do as well as the graph network

![Phase 4](../results/figures/model_graph_network.png)

Every method here starts from an action model that never saw these 335 matches, then
adjusts it. The table shows how much each one reduces the loss.

| Method | Scoring | Conceding |
|---|---|---|
| Simple position counts | 0.14% (0.04% to 0.23%) | 0.27% (0.12% to 0.43%) |
| Graph network, average of two runs | 0.11% (0.04% to 0.19%) | 0.28% (0.11% to 0.46%) |
| Both combined | 0.17% (0.11% to 0.24%) | 0.31% (0.16% to 0.47%) |
| Same network, players removed | -0.03% (-0.07% to 0.01%) | 0.17% (0.04% to 0.30%) |

- **Positions help with scoring.** With the players removed, the network's gain disappears.
- **For conceding, only part of the gain comes from positions.** The network without players
  keeps more than half of it. The simple counts still beat the same method without
  positions, by 0.17% (0.06% to 0.29%).
- **The graph network did not beat the simple counts.** The difference is -0.03% for scoring
  (-0.12% to 0.07%) and 0.00% for conceding (-0.12% to 0.14%).
- **These gains are small.** They are well under 1% of the loss.

### The network does understand the pitch

It learned to predict whether a pass succeeds before it learned about goals.

| Model | Better than guessing | AUC |
|---|---|---|
| Pass distance | 13% | 0.71 |
| Start and end of the pass | 38% | 0.89 |
| Graph network | 49% | 0.94 |

For failed passes, the recorded end is where the ball was stopped, which makes this task
easier for all three. The skill is real, but it adds little about goals, probably because the
action model already knows how each action turned out.

### This was the second attempt

In the first attempt every model learned directly from goals, and none added anything clear
(`results/metrics/graph_network_first_attempt.json`). Goals are too rare for 335 matches to teach a network
much. In the second, models learned from how promising the situation was three actions later
(`outlook` in `football_value/values.py`) and were still judged on real goals. The change was made after
seeing the first results on the same matches, so the locked test in section 8 is the fair check.

## 8. The final test: the simple model holds up

The 85 locked matches were opened once, on 2 January 2027. [The plan](test_plan.md) and the
code were published first, and the run used that exact version (commit `3533a6f`). No model
was changed afterwards.

### The main question: passed

**The simple model works on matches it had never seen.** Its loss for scoring is 4.1% lower
than the ball position model's (95% interval 3.2% to 5.1%). It won on both sets of matches.

| Better than guessing | Practice matches | Final test |
|---|---|---|
| Ball position, scoring | 8.0% | 8.1% |
| Simple model, scoring | 13.0% | 11.9% |
| Simple model, conceding | 13.5% | 17.1% |

### The other questions

![Final test](../results/figures/model_final_test.png)

| Question | Scoring | Conceding |
|---|---|---|
| Are the percentages honest? Actual divided by predicted | **Yes**, 0.90 (0.80 to 1.01) | **Yes**, 0.92 (0.78 to 1.06) |
| Is the transformer better than the simple model? | Not settled, 0.11% (-0.31% to 0.56%) | Not settled, -0.06% (-0.74% to 0.64%) |
| Do position counts help? | Not settled, 0.11% (-0.02% to 0.24%) | Not settled, 0.18% (-0.04% to 0.43%) |
| Does the graph network help? | Not settled, 0.13% (-0.04% to 0.31%) | **Yes**, just, 0.44% (0.002% to 0.88%) |
| Do counts and graph together help? | **Yes**, 0.17% (0.03% to 0.31%) | **Yes**, 0.34% (0.02% to 0.67%) |
| Is the graph network better than counts? | Not settled, 0.02% (-0.12% to 0.17%) | Not settled, 0.25% (-0.01% to 0.53%) |

- **The percentages were too high for Euro 2024.** They pass over all 85 matches, but only
  narrowly for scoring. At the Euros, goals came at 0.84 of the predicted rate for scoring
  (0.70 to 0.98) and 0.80 for conceding (0.63 to 0.97). The Bundesliga was close to 1.
- **The small gain from positions showed up again.** Every position method pointed the same way
  as in Phase 4, and the gain from using both for scoring was the same size, 0.17%.
- **The transformer question is still open,** as the plan expected. 85 matches are too few to
  settle a gain this small.

### Club or international training

Each version learned from 244 men's matches. The table shows the gain from learning on the
same kind of football as the test.

| Tested on | Scoring | Conceding |
|---|---|---|
| Euro 2024 | Not settled, -0.26% (-0.87% to 0.39%) | **Yes**, 1.39% (0.44% to 2.45%) |
| Bundesliga | **Yes**, 0.93% (0.26% to 1.63%) | Not settled, -0.27% (-1.67% to 1.02%) |

There is some evidence that the kind of football matters, in two of the four comparisons. The
version trained on all 3,300 matches beat both, so more data helped more than matching the
style.

### How far to trust this

Only the main question was planned as the main test. With this many other comparisons, one or
two narrow "yes" answers could be luck. Every Bundesliga match involves Leverkusen, and both
sets are men's football.

## Limits

- **Defending is undervalued.** The data records actions on the ball, so good positioning
  and marking earn almost nothing. Do not use this to rank defenders.
- **Finishing includes luck.** A goal earns 1 minus the chance before it, so a hot streak
  raises a player's value.
- **Winning a penalty earns no direct credit.** The cost goes to the player who fouled.
- **Team strength is not removed.** Players in strong teams have more good options.

## Data source

<img src="statsbomb-logo.png" alt="StatsBomb" width="320">

Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data).
