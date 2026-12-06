# QA/QC of the simulation engine

Audit performed 2026-12-06 on the real 2027 league: 2026 rosters, 2024–26 stats, minor-league translations
and Steamer projections, with default assumptions.

The audit had three parts:

1. **Accounting invariants for every simulated game** (`tools/qa_check.py`, and `tests/test_qa.py` for CI).
   * Line score = batters' R = opposing pitchers' R.
   * Hits = 1B+2B+3B+HR on both sides of the box score.
   * PA = AB+BB+HBP+SF and PA = opposing BF.
   * K, BB, HBP and HR agree between hitters and pitchers.
   * ER ≤ R for every pitcher.
   * Exactly 3 outs per half-inning, except a walk-off half.
   * Exactly one W and one L, at most one save (for the winner), and one starter per side.
2. **League distributions vs real MLB**: runs, shutouts, extra innings, one-run games, home win%, starter
   length, bullpen usage, pitch counts, SB/CS, errors, LOB, GIDP, SF, WP, saves, holds, ER/R.
3. **Code review** of the game engine: rules, baserunning, the manager, decisions and reproducibility.

## Problems found and fixed

| # | Problem | Effect | Fix |
|---|---|---|---|
| 1 | On a single, a runner thrown out at home could be followed by the trail runner being thrown out at third, and the pitcher was credited with both outs even when only one was needed. | About 1 game in 1,000 had 28 or more outs in 9 innings (inflated IP, lower ERA). | Extra outs on a hit are capped at the outs remaining. After a throw home, the trail runner takes second rather than trying for third. |
| 2 | Walk-off hits scored every runner. | Non-HR walk-offs won by 2–4 runs (MLB rule 9.06(f): the game ends when the winning run scores). | Only the winning run counts unless it's a home run. The batter is credited with as many bases as the winning runner advanced, so a "double" that scores the runner from third is a single. Outs after the winning run are ignored. |
| 3 | A home run's batted-ball details were drawn from the random stream only when logging was on. | The same seed gave a **different game** with and without play-by-play, so a season game could not be reproduced as a logged single game. | The details are now always drawn. Tested: the same seed gives an identical game with or without logs. |
| 4 | The wild-pitch rate (per batter faced) was applied only to PAs with runners on base, and passed balls were added to the pitcher's wild pitches. | About half the real wild pitches; passed-ball runs counted as earned. | Rates are divided by the share of PAs with runners on. Passed balls are separate events, and their runs are unearned. |
| 5 | Earned runs: only runners who reached on an error (or the extra-inning runner) were unearned. | ER/R 0.95 vs MLB ~0.92. | Innings are reconstructed without the errors: once outs plus errors reach 3, later runs in the inning are unearned. Passed-ball runs are unearned too. ER/R is now 0.91–0.92. |
| 6 | Bullpen usage: long relievers stayed for up to 3–4 innings, and relievers who entered mid-inning almost always pitched the next inning as well. | 3.8 pitchers per team-game vs MLB ~4.3–4.4. | Long/mop-up outings are limited (LR 6 outs, MOP 4 outs), and one-inning relievers are usually replaced at the start of the next inning. Non-long relievers are pulled after 2 runs. |
| 7 | Baserunning on hits was slightly aggressive (scoring from second on a single ~68%, from first on a double ~47%). Tag-ups from third were slightly passive. | With the fixes above, about 2–3% too many runs. | Advancement rates are re-tuned to MLB norms (~61% and ~42%), and sacrifice-fly tag-up rates are raised. |
| 8 | The extra-inning runner was taken as `order[(idx - 1) % 9]`. | Wrong runner if a lineup ever had ≠ 9 entries. | Uses the lineup length. |
| 9 | Playoff tie-breaks drew a new coin flip every time two teams were compared. | Rankings could disagree between division and wild-card selection. | One coin per team per season. |

## After the fixes

Results: 7,290 games (3 seasons), real 2027 league, default assumptions.

| | simulated | MLB |
|---|---|---|
| Invariant violations | **0** | – |
| Runs per PA | .1181 | .1180 (2026) |
| Runs per team-game (sd) | 4.55 (3.10) | 4.51 RA9 (~3.1) |
| K% / BB% / HR% | 22.3 / 8.6 / 3.09 | 22.3 / 8.6 / 3.04 |
| BABIP | .2905 | .2902 |
| AVG / OBP / SLG | .245 / .316 / .403 | – |
| Shutouts per team-game | .056 | ~.06 |
| Extra-inning games | 10.2% | ~8–9% |
| One-run games | 29.5% | ~28% |
| Home win% | .533 | ~.53 |
| Starter IP per start / pitches | 5.07 / 85 | ~5.2 / ~87 |
| Pitchers per team-game | 4.28 | ~4.3–4.4 |
| Pitches per PA | 3.90 | 3.89 |
| SB / CS per team-game | .68 / .19 | ~.7 / ~.18 |
| Errors per team-game | .55 | ~.55 |
| GIDP per PA | .0170 | .0172 |
| SF per PA | .0061 | .0071 |
| WP per team-game | .34 | ~.33 |
| Saves / holds per game | .50 / 1.05 | ~.50 / ~.95 |
| ER/R | .914 | .919 (2026 ERA/RA9) |
| Same seed with and without logging | identical | – |

### Known small differences

These were left as they are:

* **Blown saves** run a little high (.36 per game vs ~.25–.30): every reliever who enters with a lead of 3
  or fewer is in a save situation.
* **Extra-inning games** are slightly frequent: team-strength spread is a little narrow after regression.
* **Complete games** essentially never happen. Pitch limits and times-through-the-order hooks make them about
  as rare as they are in today's game.

Re-run the check on any league with:

```bash
python tools/qa_check.py --league mlb_2027.json.gz --seasons 2
```
