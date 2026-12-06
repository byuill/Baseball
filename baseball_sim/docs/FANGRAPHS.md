# FanGraphs projections: status and way forward

## What bbsim needs from FanGraphs

The valuable part is **projections**: Steamer, ZiPS, THE BAT/THE BAT X, ATC, OOPSY and the FanGraphs Depth
Charts blend. They are better forecasts of 2027 talent than three-year weighted stats. They include aging,
minor-league and foreign-league performance, and they cover rookies and prospects with little or no MLB
history.

Most other FanGraphs data either duplicates what bbsim already gets from the MLB Stats API and Baseball Savant
(stats, splits, park factors, Outs Above Average) or isn't used by the at-bat model (plate discipline, pitch
values).

## Current status (tested 2026-12-06)

| Route | Result |
|---|---|
| Web pages (`www.fangraphs.com/...`) from a script | **Blocked.** Cloudflare "Just a moment..." bot challenge (HTTP 403). |
| JSON behind the projections page (`/api/projections?type=<system>&stats=bat\|pit&pos=all&team=0&players=0&lg=all`), requested by bbsim with an honest program User-Agent | **Works.** Steamer: 4,165 hitters and 5,171 pitchers. Depth Charts: 657 hitters. ZiPS, THE BAT X and ATC return 0 rows because they aren't published for 2027 yet. |
| This cloud environment's network policy | `www.fangraphs.com` had to be added to the allowed hosts. |

bbsim's "Download from FanGraphs" button and `python -m bbsim projections --fetch steamer` behave as follows:

* Each makes **one request per system and per hitters/pitchers**, and caches the result in
  `bbsim_data/projections/`.
* They don't retry in a loop, impersonate a browser, or try to solve or bypass the bot challenge. If FanGraphs
  answers with a challenge, bbsim stops and prints the manual-export instructions below.

### Why this route is fragile

* FanGraphs has **no official or documented public API**. The endpoint is the one their own web page uses, and
  it can change or be put behind the challenge at any time. pybaseball's FanGraphs functions have broken this
  way repeatedly.
* Automated access is governed by **FanGraphs' terms of use**. Read them before relying on the download,
  especially for anything beyond personal, non-commercial use. Keep the volume minimal; bbsim caches, so a
  season needs only a handful of requests. If you use FanGraphs data regularly, a FanGraphs membership supports
  the site.

## Way forward if the download stops working

These options are ranked by reliability. All of them feed the same import code, so nothing else in bbsim
changes.

1. **Export the CSV by hand (recommended fallback; about a minute per system).**
   * Open <https://www.fangraphs.com/projections> in a browser and choose the system (e.g. Steamer), *Batters*
     and *All*.
   * Click **Export Data**. Repeat for *Pitchers*. Depending on the page, exporting may require a free account
     or a membership.
   * In bbsim, go to **Data tab → Projections & minor leagues → Import projection files...** (or run
     `python -m bbsim projections --league mlb_2027.json.gz --file batters.csv pitchers.csv --add-missing`).
   * The importer recognises FanGraphs' column names (`Name, Team, PA, ..., SO, ..., MLBAMID`, plus `TBF`/`IP`
     for pitchers). It matches players by `MLBAMID`, which is the MLB Stats API id bbsim uses, and falls back to
     name plus team.
2. **Save the page's JSON by hand.** In the browser's developer tools (Network tab), save the
   `api/projections?...` response as a `.json` file and import it the same way. This is useful when a system
   is visible on the site but has no export button.
3. **Other projection sources in the same CSV shape.** Any CSV with the columns above imports directly. Without
   an `MLBAMID` column, matching falls back to names. For reliable matching, add the MLBAM id from an ID
   crosswalk such as the Chadwick Bureau register
   (`github.com/chadwickbureau/register`, columns `key_mlbam` and `key_fangraphs`).
4. **No external projections at all.** bbsim's own talent estimate still works without FanGraphs:
   * Marcel-weighted MLB stats with regression (Assumptions → Talent source = *stats*).
   * Minor-league stats translated to MLB equivalents. These are downloaded from the MLB Stats API, which is
     open, and are adjusted per league and per level.

   This covers most of what projections add for rookies. In testing, Walker Jenkins' translated line
   (.257/.330/.402) came within a few points of Steamer's (.256/.333/.419).

## How projections are used in the simulation

*Assumptions → Talent source*:

* **stats**: regressed MLB stats plus minor-league equivalents (MLEs).
* **projections**: the projection wherever one exists.
* **blend** (default): `w·projection + (1 − w)·stats`, where `w = 1 − (1 − projection weight)·min(history/300, 1)`.
  * An established regular gets the *projection weight* (default 0.5).
  * A rookie with little MLB or translated minor-league history leans almost entirely on the projection.

Details:

* Players without a projection always use stats.
* Projections are converted to per-PA rates: K, BB, HBP, HR, BABIP, the double and triple shares of hits, and
  stolen-base attempt and success rates.
* With "neutralize home park" on, they are park-neutralised for the player's projected team.
* Batted-ball profiles, platoon splits, defense and speed still come from Statcast and the MLB splits.
* For pitchers without MLB history, the projected G, GS and IP also set the role (starter or reliever) and the
  stamina.
* League totals stay calibrated in every mode, because the run-environment normalisation rescales to the real
  league. In tests over 8 seasons:

  | Talent source | Runs per team-game |
  |---|---|
  | stats | 4.51 |
  | blend | 4.56 |
  | projections | 4.50 |
  | real 2026 | 4.51 |
