# What 1,517 matches say about football

Before looking at players, I explored the data itself. These stories come from 2.6 million actions
in the Premier League, La Liga, Serie A and Ligue 1 in 2015/16, where the free data has almost
every match.

## 1. The danger zone is tiny

![Danger map](results/figures/data_danger_map.png)

Having the ball near the penalty spot is nearly **7 times** more dangerous than having it
outside the box, and more than **20 times** more dangerous than at the halfway line.

**Why it matters:** a pass that reaches the dark area is worth far more than a tidy one in
midfield. This is the idea behind the whole model.

## 2. Four in ten shots are mostly wasted

![Long shots](results/figures/data_long_shots.png)

Shots from outside the box are **40% of all shots but only 13% of goals**. About 1 in 31 goes in.

**Why it matters:** shooting from closer pays far better, if you can get there. Most passes into the
box don't arrive, so it is a trade-off.

## 3. Win the ball high up the pitch

![Ball won](results/figures/data_ball_won.png)

Winning the ball in the final third leads to a goal nearly **6 times** as often as winning it in
your own third. It is also rare: only about 1 ball in 29 was won there.

**Why it matters:** it is the case for pressing, in one chart.

## 4. Corners are overrated

![Restarts](results/figures/data_restarts.png)

The crowd gets up for every corner, but a goal follows only about **1 time in 26**. That still
beats a typical free kick.

## 5. Stay until the end

![Goals by time](results/figures/data_goals_by_time.png)

The last 15 minutes bring **39% more goals** than the first 15, before counting stoppage time.

## 6. The first goal is worth a lot

![First goal](results/figures/data_first_goal.png)

The team that scores first wins **70%** of the time and loses only 10%. Part of this is simply that
better teams tend to score first.

## 7. Same game, different leagues

![Fouls](results/figures/data_fouls.png)

Serie A matches had **33 fouls** on average, against **25** in the Premier League. The data cannot
say whether players were rougher or referees stricter.

## How to read these

- They describe four leagues in one season, all men's football. Other seasons may differ.
- They show what tends to go together, not what causes what.
- "Within 10 actions" counts passes, runs, tackles and so on by either team.
- I left out the matches locked away for the final test.

Numbers: [`data_stories.json`](results/data_stories.json). Code:
[`explore_data.py`](scripts/explore_data.py).

**Next:** [the players nobody counts →](FINDINGS.md)

## Data source

<img src="docs/statsbomb-logo.png" alt="StatsBomb" width="320">

Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data).
