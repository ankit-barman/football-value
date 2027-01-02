# Phase 5 test plan

Written on 2 January 2027, before any model was run on the locked matches.

## Why this plan exists

The locked matches can be used once. If I looked at the results and then changed a model,
the test would no longer be fair. So the models, the questions and the rules are fixed here
first.

## The locked matches

| Matches | Total | With player positions |
|---|---|---|
| Euro 2024 (men, international) | 51 | 51 |
| Bundesliga 2023/24 (men, club, every match involves Leverkusen) | 34 | 31 |
| **Total** | **85** | **82** |

So far these matches have only been downloaded, labelled and checked for errors with the rest
of the data. No model has learned from them or made predictions on them.

## The models

Nothing is tuned in this phase. All settings stay as they were in Phases 2 to 4.

| Name | What it is |
|---|---|
| Average | Always predicts the average rate from the learning matches |
| Ball position | XGBoost that only knows where the ball ends up |
| **Simple model** | XGBoost on the last three actions, exactly as saved in `models/` |
| Transformer | Average of three 10-action transformers, retrained with the same settings |
| Action model | XGBoost trained only on matches without positions, as in Phase 4 |
| Position counts | The action model, adjusted with 11 simple position facts |
| Graph network | The action model, adjusted by the average of two graph networks |
| Counts and graph | Average of the last two |

The position models learn from all 335 unlocked matches that have positions.

## The questions

### Main question

**1. Does the simple model work on new matches?**
It passes if its log loss for scoring is lower than the ball position model's, and the whole
95% interval is above zero.

### Other questions

| Question | Comparison | Answer is "yes" if |
|---|---|---|
| 2. Are its percentages honest? | Actual against predicted, scoring and conceding | The 95% interval for actual divided by predicted includes 1 |
| 3. Is the transformer better? | Transformer against simple model, 85 matches | The whole interval is above zero |
| 4. Do positions help? | Position counts, graph network, and both together, each against the action model, 82 matches | The whole interval is above zero |
| 5. Is the graph network better than counting? | Graph network against position counts, 82 matches | The whole interval is above zero |
| 6. Does club or international training matter? | See below | The whole interval is above zero |

Questions 1 and 3 to 6 are also reported for conceding. Every result is shown for all matches,
Euro 2024 and the Bundesliga. Only question 1 is the main test. With this many comparisons,
one of the others could look good by luck.

## The bias test

Two versions of the simple model learn from the same number of men's matches: one from 244
international matches, the other from 244 club matches. Each is tested on both kinds of
locked match.

| | Tested on Euro 2024 | Tested on the Bundesliga |
|---|---|---|
| Learned from international | Same kind | Different kind |
| Learned from club | Different kind | Same kind |

If style matters, each version should do better on its own kind. The club matches are drawn
five times at random and the predictions averaged, so one lucky draw does not decide it.

**This differs from the original plan**, which compared two versions of the graph network.
That test would have been unfair. Of the 240 international matches with positions, 125 are
women's matches, while all 95 club matches are men's. A difference could have come from
either. The effect of positions is also too small to compare on 31 matches.

## What 85 matches can and cannot show

Estimated from the earlier phases:

| Question | Gain seen so far | Likely margin of error | Can this test settle it? |
|---|---|---|---|
| 1. Simple model against ball position | 5.4% | ±1.0% | Yes |
| 3. Transformer against simple model | 0.14% | ±0.4% | No |
| 4. Positions, scoring | 0.17% | ±0.14% | Only just |
| 4. Positions, conceding | 0.31% | ±0.31% | It could go either way |

An interval that crosses zero will be reported as "not settled", not as "no effect".

## How it is measured

- Log loss on every action except goals, as in earlier phases.
- 95% intervals from 2,000 resamples of whole matches.
- Actions without a snapshot are left out of questions 4 and 5.

## The rules

1. **Rehearse first.** The full script runs on the practice matches to find mistakes.
2. **Freeze.** The code and this plan are published before the locked matches are used.
3. **Run once.** No model or setting changes after that.
4. **Report everything**, including results that disagree with earlier phases.
5. **If a bug is found afterwards,** fix only the bug, and publish both results with the reason.

## What happens next

The app in Phase 6 uses the simple model. It will only use the position models, for matches
with positions, if question 4 is a clear "yes" for scoring. If the simple model fails question
1, the app waits until the reason is understood.

## Rehearsal record

On 2 January 2027 the full script (`scripts/final_test.py`) ran from start to finish on 40
practice matches, with fewer learning matches and shorter training to save time. It found one
mistake, in how the small practice sample was chosen, which does not affect the real test. The
script also reproduces the published Phase 2 score exactly on all 576 practice matches. No
model or setting was changed.

## Known weak spots

- Every Bundesliga match involves Leverkusen, who were dominant that season. This tests an
  unseen season, not a typical league.
- The learning matches include Leverkusen's 2015/16 season.
- Both locked sets are men's football, so the test says nothing about women's matches.
