# bbsim: an MLB simulator that resolves every plate appearance

bbsim downloads current MLB rosters, player statistics, Statcast batted-ball and fielding data, and ballpark
factors. It builds a league from them and simulates **single games, full seasons (with playoff odds), or any
suite of games you design**. Each game is played one plate appearance at a time:

1. **Plate-appearance outcome.** The batter's and pitcher's rates for K / BB / HBP / HR / ball in play are
   combined. Before combining, the rates are regressed, split by handedness and adjusted for the player's home
   park. You choose the combination method (generalised Log5 by default). The result is then adjusted for the
   park (by batter handedness), home-field advantage, times through the order and pitcher fatigue.
2. **Batted ball.** If the ball is put in play, its type (GB/LD/FB/PU), direction (pull/centre/oppo) and
   whether it is hit hard come from **both** the hitter's and the pitcher's Statcast tendencies.
3. **Defense.** The ball goes to a specific fielder. Whether it becomes a hit or an out depends on the ball's
   type, direction and quality, the batter's sprint speed and **that fielder's Outs Above Average**. Errors,
   extra bases (park 2B/3B factors), double plays, fielder's choices, sacrifice flies, outfield arms, steals
   against the catcher's pop time, and wild pitches/passed balls are all modelled.

A manager handles pitch counts, starter hooks, bullpen roles, closers in save situations, rotation rest,
bullpen fatigue, rest days and platoon lineups. Every game is logged, and results are summarised for players,
teams and the league.

Single games can be watched in **Pixel Park**, an animated 1980s-style replay (see below).

![Teams](docs/teams.png)

## Install and run

```bash
cd baseball_sim
pip install -r requirements.txt
python run_gui.py            # or: python -m bbsim gui
```

Linux needs Qt's system libraries (e.g. `apt-get install libegl1 libxkbcommon0 libfontconfig1`).
Data, league files and outputs go to `baseball_sim/bbsim_data/`. Set the `BBSIM_HOME` environment variable
to use another folder.

## The GUI

| Tab | What it does |
|---|---|
| **1. Data** | Choose the roster season, "current rosters", up to 3 stat seasons with Marcel weights (5/4/3), the schedule season, and which data sets to fetch (including minor-league stats). Then *Download*, *Build league from cache* or *Download + build*. You can also load and save league files, create a synthetic (fictional) league, or rebuild depth charts. **Projections & minor leagues**: download projections from FanGraphs or import FanGraphs CSV exports (optionally adding projected prospects as free agents), and attach translated minor-league stats. |
| **2. Teams & lineups** | Active roster and reserves, each player's role, and the home park's factors. Edit the lineups vs RHP and vs LHP (player + position), drag to reorder the rotation and bullpen, and pick the closer and setup men. You can also auto-build or validate. Double-click a player for splits, sim ratings, a batted-ball chart, pitching, Statcast and fielding. |
| **3. Players** | Search or filter every player (team, free agents, batters/pitchers, position, minimum PA/BF, synthetic). |
| **4. Roster editor** | Two team panels, either of which can be the free-agent pool. Trade (any number for any number), move, release and switch players between active and reserve. **Create synthetic players** from archetypes or from scratch (rates, batted-ball profile, speed, defense by position), or clone and edit a real player. Depth charts rebuild automatically if you want. Save the league under any name. |
| **5. Assumptions** | Every modelling choice (listed below), with presets and save/load as JSON. |
| **6. Simulate** | **Single game**: pick teams, starters and park; play it once for a box score, play-by-play and the Pixel Park replay, or N times for odds. **Season(s)**: the real downloaded schedule or a generated one, replicated N times across several processes. **Suite**: a table of matchups (away, home, park, number of games) with round-robin and "team vs all" helpers; suites can be saved and loaded. |
| **7. Results** | League environment vs real rates; standings with mean, sd, min and max wins, run differential, Pythagorean record, and playoff/division/bye odds; suite matchup win %; batting and pitching tables (with real-stat comparison); game log; box score and play-by-play; charts (win distribution, RS vs RA, run distribution, spray charts). Every table exports to CSV. **Watch game in Pixel Park** opens the retro replay of a single game. |
| **Matchup lab** | One batter vs one pitcher in a chosen park against a chosen defense. Shows the expected outcome probabilities under **every combination method side by side**, the full breakdown, and the pitcher vs a whole lineup. |
| **Stadiums** | Statcast park factors (all, LHB, RHB), dimensions, roof and surface for all 30 parks plus a neutral park. Edit them, create custom parks and assign home parks. |

| Assumptions | Matchup lab |
|---|---|
| ![](docs/assumptions.png) | ![](docs/matchup_lab.png) |

| Season standings (4 replicates) | Logged batted balls |
|---|---|
| ![](docs/standings.png) | ![](docs/spray_chart.png) |

## Pixel Park: retro replay of a single game

![Pixel Park](docs/pixel_park.gif)

Pixel Park replays a simulated single game as an 8-bit-style video game. It is an original design: its own
palette, sprites and 5x7 font, drawn on a 320×224 framebuffer and scaled up with hard pixel edges and
optional CRT scanlines. It opens automatically after a single game (Simulate tab, *N = 1*), from **Results →
Watch game in Pixel Park**, with `python -m bbsim game ... --watch`, or with
`python -m bbsim replay <output folder>/game.json --league ...`.

What you see:

* **The ballpark.** The fence follows the park's real dimensions, with distances painted on the wall.
* **The players.** Fielders, umpire, batter (in the correct box for his handedness) and runners, in team
  colours.
* **Each play.** The ball's flight and shadow, fielders running down the ball, throws, runners rounding the
  bases, and OUT flashes. Banners mark strikeouts, hits, double plays, home runs (with fireworks), walk-offs
  and pitching changes.
* **The scoreboard.** Line score, R/H/E, inning, balls/strikes/outs and the base runners. A ticker shows the
  batter's line, the pitcher's pitch count and the play-by-play text.
* **Controls.** Play/pause, previous/next play, restart, end, speed 0.5x–16x, every pitch or final pitch
  only, scanlines, and optional chiptune sound effects (Qt Multimedia). A clickable list of every play lets
  you jump around. Keys: space, ←, →, Home, End.

What comes from the simulation:

* **From the engine:** every result, the batted-ball type and direction, the fielder, the runner movements,
  outs, scores and pitch counts. They come from the engine's structured event log (`res["events"]`), which
  is recorded for single games.
* **Cosmetic:** the ball/strike sequence, which matches each PA's simulated pitch count and result, and the
  exact landing spots and throws. The engine resolves a plate appearance in one step.

## Modelling choices (Assumptions tab)

**How the batter and pitcher distributions are combined.** This is set separately for the PA outcome, the
hit-on-contact rate, the batted-ball type, contact quality and spray direction.

* `odds_ratio`: generalised Log5. For each outcome i the odds are scaled as *odds(b)·odds(p)/odds(lg)*,
  then normalised. This is the default.
* `average`, `weighted` (batter weight 0–1), `geometric` (normalised).
* `batter` only, `pitcher` only, `league` only: useful as baselines.
* *Normalize to league run environment*: corrects the non-linearity of combining, so the regulars reproduce
  the real league's K/BB/HR/BABIP.

**Talent.**
* Regression to the mean uses stabilisation constants per outcome, times a multiplier. The target is a blend
  of league and replacement level, or either one.
* Optionally, each replicate samples "true talent" from the Beta posterior.
* Optional daily hot/cold form.
* **Talent source**: *stats*, imported *projections*, or a *blend* (default). In the blend, players with little
  history lean on the projection.
* **Minor-league stats** are translated to MLB equivalents. They can be turned on or off, and their weight
  can be adjusted.

**Platoon.** Use each player's observed split (regressed), a league-average platoon split, or none.

**Parks.**
* Statcast factors are on/off, with a strength multiplier and an option for handedness-specific factors.
* Players' stats can be neutralised for their home park.
* An artificial-turf ground-ball bonus can be applied.

**Balls in play.**
* Choose between the batted-ball + fielder model and a simple player-BABIP model.
* *BABIP anchoring* keeps each hitter's established BABIP skill.
* *Fielder skill weight* scales the effect of Outs Above Average.
* Errors (with a multiplier), sprint-speed effects and outfield-arm effects can each be turned on or off.

**Context.** Home-field advantage, the times-through-the-order penalty (2nd and 3rd+ time) and pitcher fatigue.

**Rules & manager.**
* Extra-inning runner and maximum innings.
* Steals (with an attempt multiplier) and wild pitches.
* Starter pitch limits, hook after N runs and max times through the order; reliever pitch limit.
* Closer usage, rest rules, rest days and a separate lineup vs LHP.

**Presets:** default; classic Log5 on raw stats; simple average; batter-dominant; pitcher-dominant; pure
batted-ball + defense; neutral environment; high uncertainty; old-school rules.

## Data sources

* **MLB Stats API** (`statsapi.mlb.com`): teams, 40-man and active rosters, player bios, season batting,
  pitching and fielding stats, platoon splits (vs L / vs R), venues and dimensions, and the schedule.
* **Baseball Savant** (`baseballsavant.mlb.com`):
  * Statcast batter and pitcher profiles: K%, BB%, GB/LD/FB/PU, pull/straight/oppo, hard-hit, barrel and xwOBA.
  * Sprint speed.
  * Outs Above Average by position, outfield arm strength and catcher pop time.
  * Statcast park factors by batter handedness (3-year rolling).

* **Minor leagues** (MLB Stats API, Triple-A to Single-A): stats are translated into MLB-equivalent lines.
  * Each player is normalised against his own league's environment, so the Pacific Coast League and the
    International League are handled separately.
  * Level-difficulty factors and level-reliability weights are then applied (`bbsim/data/minors.py`).
  * Rookies and call-ups are therefore rated from real evidence rather than the league prior.
* **Projections** (optional): FanGraphs Steamer, ZiPS, THE BAT, ATC, OOPSY or Depth Charts.
  * Import them from the Data tab or with `python -m bbsim projections`.
  * Sources are a FanGraphs CSV export (always works) or a best-effort direct download (works at the time of
    writing; FanGraphs has no official API).
  * Projected players who aren't on a 40-man roster can be added as free agents.
  * See [docs/FANGRAPHS.md](docs/FANGRAPHS.md) for the current status and fallbacks.

Raw downloads are cached under `bbsim_data/raw/<season>/` and `bbsim_data/projections/`. Builds can be re-run
offline.

## Calibration check (real 2026 data, 2027 schedule, default assumptions)

| | simulated | real 2026 / MLB |
|---|---|---|
| Runs per PA | .1181 | .1180 |
| Runs per team-game | 4.55 | 4.51 (RA9) |
| K% | 22.3% | 22.3% |
| BB% | 8.6% | 8.6% |
| HR% | 3.09% | 3.04% |
| HBP% | 1.11% | 1.11% |
| BABIP | .2905 | .2902 |
| GIDP per PA | .0170 | .0172 |
| ER/R | .914 | .919 |
| Pitchers per team-game | 4.28 | ~4.3–4.4 |
| Home win % | .533 | ~.53 |

**QA/QC.**
* `tests/test_qa.py` checks box-score accounting invariants, the walk-off rule, the event log, and that the
  same seed gives the same game whether or not it is logged.
* `tools/qa_check.py` runs whole seasons and compares the league's distributions with MLB.
* See [docs/QA.md](docs/QA.md) for the audit and the fixes it produced.

Speed: about 2 ms per game, so a full 2,430-game season takes about 5 s on one core. Seasons run in parallel.

## Command line

```bash
python -m bbsim download --season 2026 --stats 2026 2025 2024 --schedule 2027
python -m bbsim build    --season 2026 --stats 2026 2025 2024 --schedule 2027   # -> bbsim_data/leagues/mlb_2027.json.gz
python -m bbsim season   --league mlb_2027.json.gz --reps 10 --workers 4 --set pa_method=average
python -m bbsim game     --league mlb_2027.json.gz --away LAD --home NYY [--watch]   # --watch: Pixel Park
python -m bbsim replay   bbsim_data/outputs/<run>/game.json --league mlb_2027.json.gz
python -m bbsim suite    --league mlb_2027.json.gz --suite suite.json --reps 5
python -m bbsim synthetic                                                      # offline demo league
python -m bbsim minors      --league mlb_2027.json.gz --download                 # attach minor-league MLEs
python -m bbsim projections --league mlb_2027.json.gz --fetch steamer --add-missing
python -m bbsim projections --league mlb_2027.json.gz --file steamer_bat.csv steamer_pit.csv
```

`--league` accepts a path or a file name in `bbsim_data/leagues/`. `--preset NAME`, `--settings file.json`
and `--set key=value ...` select assumptions. A suite file is a JSON list such as
`[{"away": "LAD", "home": "NYY", "games": 20, "park": null, "label": "WS preview"}]`. A `park` of `null` means
the home team's park; otherwise give a park id from the Stadiums tab.

## Outputs

Each run writes a time-stamped folder in `bbsim_data/outputs/` containing:

* `settings.json`, `run_config.json` (with seeds, so runs are reproducible)
* `games.csv`, `batting_summary.csv`, `pitching_summary.csv`, `team_summary.csv`
* `standings_by_replicate.csv`, `suite_summary.csv`
* per-game player logs (`batting_game_logs.csv`, `pitching_game_logs.csv`)
* optional `play_by_play.txt` and `batted_balls.csv`
* `league_summary.json`, `summary.txt`
* `game.json` for a single game: the full result including its event log (for `bbsim replay`)

## Layout

```
bbsim/
  data/     http cache, MLB API + Savant downloaders, league builder, synthetic players/leagues
  model/    Player, Team, Park, League, depth-chart optimiser (exact lineup/position assignment)
  engine/   settings, combination methods, ratings, matchup model, game, season/suite, results, runner
  gui/      PySide6 application (one module per tab) + retro_viewer.py (Pixel Park)
tests/      engine, QA invariants, projections, GUI and viewer tests (pytest; GUI tests run offscreen)
tools/      qa_check.py (season-scale QA/QC report)
```
