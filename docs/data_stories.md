# 12 stories from the data

Before looking at players, I explored the data itself. These stories come from 2.6 million actions
in the Premier League, La Liga, Serie A and Ligue 1 in 2015/16, where the free data has almost
every match. Story 12 uses four World Cups.

## 1. The danger zone is tiny

![Danger map](../results/figures/data_danger_map.png)

Having the ball near the penalty spot is nearly **7 times** more dangerous than having it
outside the box, and more than **20 times** more dangerous than at the halfway line.

**Why it matters:** a pass that reaches the dark area is worth far more than a tidy one in
midfield. This is the idea behind the whole model.

## 2. Four in ten shots are mostly wasted

![Long shots](../results/figures/data_long_shots.png)

Shots from outside the box are **40% of all shots but only 13% of goals**. About 1 in 31 goes in.

**Why it matters:** shooting from closer pays far better, if you can get there. Most passes into the
box don't arrive, so it is a trade-off.

## 3. Win the ball high up the pitch

![Ball won](../results/figures/data_ball_won.png)

Winning the ball in the final third leads to a goal nearly **6 times** as often as winning it in
your own third. It is also rare: only about 1 ball in 29 was won there.

**Why it matters:** it is the case for pressing, in one chart.

## 4. Corners are overrated

![Restarts](../results/figures/data_restarts.png)

The crowd gets up for every corner, but a goal follows only about **1 time in 26**. That still
beats a typical free kick.

## 5. Stay until the end

![Goals by time](../results/figures/data_goals_by_time.png)

The last 15 minutes bring **39% more goals** than the first 15, before counting stoppage time.

## 6. The first goal is worth a lot

![First goal](../results/figures/data_first_goal.png)

The team that scores first wins **70%** of the time and loses only 10%. Part of this is simply that
better teams tend to score first.

## 7. Myth: you are weakest right after scoring

![After scoring](../results/figures/data_after_scoring.png)

Commentators love this one. In this data, a team that has just scored concedes **less** often in the
next five minutes than later on. Celebrations use up some of that time, but even if I remove a full
minute for them, the rate stays lower.

## 8. Leicester won the league without the ball

![Leicester](../results/figures/data_leicester.png)

Leicester made only **40%** of the completed passes in their matches, **18th of 20** teams, and
finished first. In all four leagues more of the ball went with more points, but least so in the
Premier League.

## 9. A header is a much harder chance

![Headers](../results/figures/data_headers.png)

From the same distance, headers go in about **half as often** as shots with the foot, or less. From
6 to 9 metres it is 12% against 29%.

**Why it matters:** the same cross is worth more if it arrives at someone's feet.

## 10. What pressure does to a pass

![Pressure](../results/figures/data_pressure.png)

With an opponent closing in, about **12 to 14 more passes in every 100** go astray, for passes of up
to 30 metres.

## 11. Same game, different leagues

![Fouls](../results/figures/data_fouls.png)

Serie A matches had **33 fouls** on average, against **25** in the Premier League. The data cannot
say whether players were rougher or referees stricter.

## 12. Women's World Cups have fewer fouls

![World Cup fouls](../results/figures/data_world_cup_fouls.png)

The last two Women's World Cups had about **20 fouls** per 90 minutes, against **24 to 27** in the
last two men's ones here.

## How to read these

- Stories 1 to 11 describe four men's leagues in one season. Other seasons may differ.
- They show what tends to go together, not what causes what.
- "Within 10 actions" counts passes, runs, tackles and so on by either team.
- I left out the matches locked away for the final test.

Numbers: [`data_stories.json`](../results/metrics/data_stories.json). Code:
[`explore_data.py`](../scripts/explore_data.py).

**Next:** [the players nobody counts →](findings.md)

## Data source

<img src="statsbomb-logo.png" alt="StatsBomb" width="320">

Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data).
