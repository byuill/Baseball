# Forecasting and projected season deployment

This is an opt-in forecasting layer, not a claim that the simulator has been
independently validated as a preseason forecasting system.

## Build forecasts

Starting with a historical league file containing only seasons before the
target, from baseball_sim:

    python -m bbsim.data.forecast --league input.json.gz --output forecast.json.gz --target 2027

The model retrieves MLB annual totals from 2017 through the previous year
(excluding shortened 2020), tunes each of K, BB, HBP, HR and BABIP separately
for batting and pitching, and stores projected counts alongside the historical
counts. Three most recent available seasons receive a geometric decay.
Regression strength and decay are chosen using the three most recent eligible
rolling-origin folds. The residual age model (age, age over 30 and intercept,
ridge-regularized) is selected only when it improves fold RMSE; each fold's
age fit uses earlier years. This is tuning, not an independent final test.
Age uses birth date and July 1 of the target year, not currentAge. The
returning-player age fit is subject to survivorship bias. No aging of fielding,
speed or injury hazard has been empirically calibrated.

Load the forecast league in the GUI. Set Talent source to Projections for a
pure forecast or Blend to retain historical talent. The automatic depth charts
are refreshed for non-custom teams. Enable Projected playing time and
Stochastic injury availability separately under Rules & manager. Both are
off by default; roster usage targets are soft, not hard PA/BF constraints.
The season runner creates per-replicate injury state, uses same-team reserves
and reports emergency uses when no healthy replacement is available. Existing
bullpen fatigue and starter rest rules remain active. Injury risk and duration
are scenario parameters, not fitted injury predictions.

## External preseason projections and roster moves

The existing FanGraphs importer also supports live/user projections. For
historical validation use the stricter archive importer, not live downloads.
Steamer offers historical preseason downloads after registration; historical
ZiPS archives may require FanGraphs membership. No external archives are
bundled or obtained automatically. An archive manifest is an attestation of
publication date, not independent verification.

Example manifest.json (replace the hash with the actual SHA-256 and use a
verified source and release date):

    {
      "target": 2026,
      "files": [{
        "path": "steamer_bat.csv",
        "system": "steamer",
        "kind": "bat",
        "scope": "preseason",
        "published": "2025-12-15",
        "source": "actual archive URL or release identifier",
        "sha256": "actual SHA-256"
      }]
    }

    python -m bbsim.data.preseason --league forecast.json.gz --output preseason.json.gz --target 2026 --cutoff 2025-12-31 --manifest manifest.json

Multiple verified systems can be supplied; matching count lines are averaged
with equal weight. MLBAM IDs and K, BB, HR, H are required; duplicate IDs,
incorrect file hashes and dates after the cutoff are rejected. Unmatched
players retain the original projection/history. For known roster moves use
--moves moves.csv with date,mlbam,from_team,to_team,active columns. The
input roster must represent the starting point of the transaction list.
Moves after cutoff, duplicate assignments and unknown IDs are rejected.
Transactions are not automatically retrieved or simulated; future trades,
free-agent signings and prospect promotions require a separate model.

## Reproduce comparison

From baseball_sim (PowerShell: set $env:HOLDOUT_FORECAST='1' first):

    HOLDOUT_FORECAST=1 HOLDOUT_REPS=10 python tools/holdout_2026.py

The baseline is current production (stats talent, fixed roster); the enhanced
mode uses internal forecasts and projected deployment/availability. Both
use 2025-12-31 rosters and completed 2026 schedule, with no 2026 outcomes in
player ratings. Score observed results only after simulation. Reports include
rate and playing-time errors and deployment counts, plus the frozen inputs.
The 2026 test remains partly model-selection-contaminated by prior tuning of
production settings. A genuinely independent future season remains necessary.
