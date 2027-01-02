# Findings: the playmakers nobody counts

The short version, without the maths. The full tests are in [model_tests.md](model_tests.md),
and what the data says about football in general is in [data_stories.md](data_stories.md).

## 1. Gareth Barry: 0 goals, 0 assists, top 10

Going by goals and assists, Gareth Barry did nothing for Everton's attack in 2015/16. My model
ranks him **10th of 247** Premier League players for build-up play. Most of his value came from
passing.

![Hidden playmakers](../results/figures/players_hidden.png)

Build-up play here means everything except shots: passes, runs with the ball, tackles and so on.
Each player below is in the top 20 for it, yet sits at least 20 places lower for goals and assists.

| Player | Team | Goals | Assists | Rank for goals and assists | Rank for build-up play |
|---|---|---|---|---|---|
| **Gareth Barry** | Everton | 0 | 0 | 199 | **10** |
| **Leighton Baines** | Everton | 2 | 1 | 90 | **14** |
| **Eden Hazard** | Chelsea | 4 | 3 | 69 | **9** |
| **Marc Albrighton** | Leicester | 2 | 7 | 66 | **11** |
| **Cesc Fàbregas** | Chelsea | 5 | 7 | 47 | **3** |
| **Oscar** | Chelsea | 3 | 3 | 64 | **20** |
| **Manuel Lanzini** | West Ham | 5 | 2 | 59 | **17** |
| **Pedro** | Chelsea | 7 | 2 | 42 | **11** |
| **Ross Barkley** | Everton | 8 | 8 | 35 | **11** |
| **Willian** | Chelsea | 5 | 7 | 43 | **19** |
| **Wes Hoolahan** | Norwich | 4 | 7 | 28 | **8** |

Ranks are per 90 minutes, for players with at least 1,500 minutes. Equal scores share a rank.
Full table: [`hidden_playmakers.csv`](../results/tables/hidden_playmakers.csv).

**Each one does it differently.** Barry and Fàbregas do it almost only with passes. More than half of
Hazard's best moves are runs with the ball.

![Player maps](../results/figures/players_maps.png)

**Three things stand out:**

- **Chelsea finished 10th, but five of these eleven players are theirs.** The model liked how they
  moved the ball, even in a poor season.
- **Norwich went down with one of the league's best creators, on this measure.** Hoolahan ranks 8th, just behind
  Coutinho.
- **Leicester's title was not only Mahrez and Vardy.** Albrighton ranks 11th for build-up play.

## 2. A brilliant pass that everyone forgot

![Fàbregas pass](../results/figures/players_hidden_pass.png)

Chelsea against Aston Villa, 59th minute. Cesc Fàbregas finds Diego Costa in the box, and the
chance of a goal jumps from **6% to 29%**. Costa doesn't score.

No goal means no assist, so goals and assists record nothing. My model gives Fàbregas the credit.

## 3. The best overall: Riyad Mahrez

![Players](../results/figures/players_top_12.png)

Add the shots back in and Mahrez comes first, in the season Leicester won the league. The model
never saw a Premier League match from that season while it was learning.

## 4. The simple model held its own against the fancy AI

I built three kinds of model. The simple one did about as well as the other two.

| What I tried | What happened |
|---|---|
| Simple model (XGBoost) | 12% better than guessing in the final test |
| Transformer, the kind of AI behind chatbots | No clear improvement |
| Graph network that sees where players stand | A tiny gain, about the same as just counting nearby players |

## 5. It passed a test I couldn't cheat

I locked 85 matches away, published [the rules](test_plan.md), then opened them once. The simple
model clearly beat one that only knows where the ball is. At Euro 2024 it expected more goals than
were scored, and that is in the results too.

## Before you quote this

- **It is one way to measure a player, not the final word.** A high rank means his actions tended
  to raise his team's chances.
- **The ranking is fairly steady, but not exact.** Split the season into two random halves and the
  two sets of scores correlate at 0.70. Small gaps between players mean little.
- **Strikers look worse than they are.** They receive the ball in hard places and lose it often.
  Lukaku scores below zero for build-up play.
- **Defenders are undervalued.** Good positioning never touches the ball, so the data misses it.
- **Good teammates help.** The model does not adjust for team strength.
- **Goals and assists are StatsBomb's count,** which can differ slightly from official figures.

## Data source

<img src="statsbomb-logo.png" alt="StatsBomb" width="320">

Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data).
