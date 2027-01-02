# Football's hidden playmakers

**Gareth Barry played 2,971 minutes in the 2015/16 Premier League. 0 goals. 0 assists.
My model ranks him 10th of 247 players for build-up play.**

Goals and assists only count the end of a move. I trained a model on about 3,000 other matches to
score *every* pass, run and tackle by one question: did it bring a goal closer?

![Hidden playmakers](results/figures/hidden_playmakers.png)

| Player | Goals | Assists | Rank for goals and assists | Rank for build-up play |
|---|---|---|---|---|
| Gareth Barry, Everton | 0 | 0 | 199 | **10** |
| Eden Hazard, Chelsea | 4 | 3 | 69 | **9** |
| Marc Albrighton, Leicester | 2 | 7 | 66 | **11** |
| Cesc Fàbregas, Chelsea | 5 | 7 | 47 | **3** |

**[See all the findings →](FINDINGS.md)**

## One pass explains the whole idea

<img src="results/figures/hidden_pass.png" alt="Fàbregas pass raises the chance of a goal from 6% to 29%" width="520">

Fàbregas finds Diego Costa in the box. The chance of a goal jumps from 6% to 29%. Costa doesn't
score, so there is no assist and the pass is forgotten. My model gives Fàbregas **+23 points**
for it.

## How it works

1. **Learn.** The model studies millions of actions and what happened next.
2. **Predict.** After every action, it estimates the chance of a goal at either end.
3. **Score.** A player earns the change he made. Lose the ball and the score goes down.

## Does it really work?

**Yes, within limits.** I locked 85 matches away, published [the test rules](TEST_PLAN.md) and
opened them once. The model was 12% better than guessing at predicting goals, against 8% for one
that only knows where the ball is. Goals are rare and partly luck, so no model gets close to 100%.

It cannot tell you who will win a match, and it is unfair to defenders and some strikers.
[Read the limits](FINDINGS.md#before-you-quote-this).

## For the technical reader

3,961 matches, 6.7 million actions and 644,000 snapshots of player positions.

| Model | Result |
|---|---|
| XGBoost on the last three actions | Won its place: nothing else was clearly better alone |
| Transformer on up to 20 actions | [Tied with XGBoost](MODEL_TESTS.md#6-the-transformer-did-not-beat-the-simple-model) |
| Graph neural network on player positions | [A small gain, matched by simple counts](MODEL_TESTS.md#7-player-positions-help-a-little-and-simple-counts-do-as-well-as-the-graph-network) |
| Final test on locked matches | [Passed](MODEL_TESTS.md#8-the-final-test-the-simple-model-holds-up) |

Every test, with its uncertainty and what did not work: [MODEL_TESTS.md](MODEL_TESTS.md).
To run it, open [notebooks/football_value.ipynb](notebooks/football_value.ipynb) in Google Colab.

**Next:** an app to explore any player's best moves.

<details>
<summary><b>Run it yourself, and how the code is organised</b></summary>

## Run it without Colab

```bash
pip install -r requirements.txt
python -m pytest -q                  # checks the logic
python scripts/build_data.py         # downloads and converts every match (about 313 MB)
python scripts/check_data.py         # checks the dataset
python scripts/train_simple.py       # trains and tests the models
python scripts/value_players.py      # values the Premier League 2015/16
python scripts/hidden_playmakers.py  # finds the hidden playmakers
python scripts/train_transformer.py  # Phase 3, needs a GPU
python scripts/train_graph.py        # Phase 4, needs a GPU
python scripts/final_test.py --rehearse  # Phase 5 on practice matches
```

## How it is organised

| Path | Contents |
|---|---|
| `fv/actions.py` | Turns raw events into actions and labels goals |
| `fv/features.py` | Describes each situation for the model |
| `fv/transformer.py` | The transformer and how it reads past actions |
| `fv/graph.py` | The graph network and how it reads a snapshot |
| `fv/values.py` | Turns predictions into a value per action |
| `fv/splits.py` | Decides which matches are for training, validation and the final test |
| `scripts/` | The steps above |
| `results/` | Metrics, player table and charts |
| `models/` | Trained models |
| `notebooks/` | Phases 1 and 2 in one notebook and Phase 3 in another, with Google Colab outputs. The Phase 4 and 5 notebooks are for Kaggle and have no saved outputs |
| `docs/` | Illustrated project plan |

The Phase 2 files in `results/` and `models/` come from the development machine run. The notebook
shows the Colab run. [MODEL_TESTS.md](MODEL_TESTS.md) compares the two.

</details>

## Rules that keep the results honest

- Euro 2024 and Bundesliga 2023/24 were locked until Phase 5, then used once. The plan was
  published first.
- Matches are split whole, so one match is never in both training and validation.
- Players are rated by a model that never saw their league season.
- Goals themselves are left out of the scoring, because predicting them would be trivial.

## Data notes

Nine of the 426 matches listed with 360 data are unusable: seven files have IDs that do
not match their events, one is damaged and one holds a single snapshot.

## Credit

<a href="https://github.com/statsbomb/open-data"><img src="docs/statsbomb-logo.png" alt="StatsBomb" width="320"></a>

**Data source: StatsBomb.** This analysis uses [StatsBomb Open Data](https://github.com/statsbomb/open-data).
The conclusions are mine and not necessarily those of StatsBomb. The raw match data is not
included here; the scripts download it from StatsBomb. Their user agreement allows research
and shared analysis, but not commercial use or redistribution of the data.

The method follows VAEP (Decroos et al., 2019).
