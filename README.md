# Which actions really help a football team score?

Goals and assists miss most of what wins matches. This project gives every pass, carry,
tackle and shot a value: how much it changed the team's chance of scoring and conceding
within the next 10 actions.

Data: **StatsBomb** ([credit](#credit))

![Player ranking](results/figures/players.png)

**Read the results:** [FINDINGS.md](FINDINGS.md) ·
**Run it:** open [notebooks/football_value.ipynb](notebooks/football_value.ipynb) in Google Colab

## Progress

| Phase | What | Status |
|---|---|---|
| 1 | Data: 3,961 matches, 6.7 million actions, 644,000 player snapshots | Done |
| 2 | Simple model: XGBoost on the last three actions | Done |
| 3 | Transformer on longer action sequences: [tied with XGBoost](FINDINGS.md#6-the-transformer-did-not-beat-the-simple-model) | Done |
| 4 | Graph neural network on player positions: [a small gain, matched by simple counts](FINDINGS.md#7-player-positions-help-a-little-and-simple-counts-do-as-well-as-the-graph-network) | Done |
| 5 | Final test on locked matches, and club vs international bias test: [passed](FINDINGS.md#8-the-final-test-the-simple-model-holds-up), following [a plan published in advance](TEST_PLAN.md) | Done |
| 6 | Match viewer app | Next |

## Run it without Colab

```bash
pip install -r requirements.txt
python -m pytest -q                  # checks the logic
python scripts/build_data.py         # downloads and converts every match (about 313 MB)
python scripts/check_data.py         # checks the dataset
python scripts/train_simple.py       # trains and tests the models
python scripts/value_players.py      # values the Premier League 2015/16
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
shows the Colab run. [FINDINGS.md](FINDINGS.md) compares the two.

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
