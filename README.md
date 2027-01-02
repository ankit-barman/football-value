# Football's hidden playmakers

![Gareth Barry: 0 goals, 0 assists, 10th of 247 players for build-up play according to my model](results/figures/hero.png)

**Goals and assists only count the end of a move. I built a model that scores *every* pass, run and
tackle by one question: did it bring a goal closer?**

**[The findings](FINDINGS.md)** · **[7 stories from the data](DATA_STORIES.md)** ·
**[How I tested it](MODEL_TESTS.md)** · **[Run it](notebooks/football_value.ipynb)**

| Matches | Actions | Players ranked | Models tested | Cost |
|:---:|:---:|:---:|:---:|:---:|
| **3,961** | **6.7 million** | **247** | **3 kinds** | **Free tools only** |

## The players nobody counts

Everyone in blue is in the top 20 for build-up play, yet far lower for goals and assists.

![Hidden playmakers](results/figures/hidden_playmakers.png)

**Each one does it differently.** Barry and Fàbregas open defences with passes. Hazard runs at them.

![Player maps](results/figures/player_maps.png)

**[See the full list →](FINDINGS.md)**

## One pass explains the whole idea

<img src="results/figures/hidden_pass.png" alt="Fàbregas pass raises the chance of a goal from 6% to 29%" width="520">

Fàbregas finds Diego Costa in the box. The chance of a goal jumps from 6% to 29%. Costa doesn't
score, so there is no assist and the pass is forgotten. My model gives Fàbregas **+23 points**
for it.

## What the data says about football

| | |
|:---:|:---:|
| ![Danger map](results/figures/data_danger_map.png) | ![Ball won](results/figures/data_ball_won.png) |
| **The danger zone is tiny** | **Win the ball high, score 6 times as often** |
| ![Long shots](results/figures/data_long_shots.png) | ![Restarts](results/figures/data_restarts.png) |
| **40% of shots, 13% of goals** | **Corners are overrated** |

**[Read all 7 stories →](DATA_STORIES.md)**

## Where this could help

- **Scouting:** spot useful players whose goals and assists look ordinary.
- **Coaching:** see which passes and runs really create danger.
- **Media and fans:** settle the "what does he even do?" argument with evidence.

This is a personal project. The free data cannot be used commercially.

## How it works

1. **Learn.** The model studied millions of actions from about 3,000 other matches, and what
   happened next.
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
python scripts/explore_data.py       # draws the data stories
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
| `fv/stories.py` | Draws the data stories and the front page images |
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
