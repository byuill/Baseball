# Experimental FanGraphs discipline priors

The existing simulator already uses FanGraphs projections and Statcast batted-ball
profiles. This feature adds a distinct empirical shrinkage target for K and BB
talent. It does not multiply outcome probabilities by Stuff+ or count the same
season as additional plate appearances.

## Import

Export single-season MLB batting and pitching totals from FanGraphs, with PA
or TBF, SO and BB (or K% and BB%), and O-Swing%, Z-Swing%, O-Contact%,
Z-Contact%, Zone%, SwStr%. Pitching exports may also contain Stuff+ and
Location+. If necessary join the leaderboards by player ID before import.
Include MLBAMID or use a Chadwick-style crosswalk CSV with key_fangraphs and
key_mlbam. Use full-season totals, not per-team rows. Percentages should be
fractions or explicitly suffixed with %. Do not mix metric definitions across
exports. Import a season preceding the season being forecast.

From baseball_sim:

    python -m bbsim.data.fangraphs_advanced --league input.json.gz --output enriched.json.gz --season 2026 --bat bat.csv --pit pit.csv --crosswalk ids.csv

Omit the crosswalk if the exports already contain MLBAM IDs. The importer never
contacts FanGraphs. It reports coverage and model diagnostics and saves raw
metrics and fitted priors in the new league file. Load that file in the GUI.

Assumptions > Talent > FanGraphs discipline prior weight defaults to zero.
Start with 0.25 or 0.5 for experiments; zero reproduces the original rating
path. Existing projections, park adjustment, platoon splits and league
normalization are retained. Synthetic players are excluded. Models are fitted
separately for batting/pitching and K/BB using weighted ridge regression of
logit rates, with leave-one-out predictions conditional on the full-sample
feature scaling. A model must beat the weighted leave-one-out mean-rate
baseline to supply priors. This is an in-season diagnostic, not evidence of
future-season predictive improvement. Stuff+/Location+ enter only if coverage
is adequate; the code does not claim they add incremental predictive skill.
No historical outcome counts are added. Raw historical outcomes and discipline
metrics remain correlated, so this is empirical regularization, not independent
Bayesian evidence. Imported data are not automatically refreshed.

## Validation before enabling by default

Compare identical seeds, rosters, schedules and projections at weights 0,
0.25, 0.5 and 1.0. Fit on year t and evaluate on year t+1; avoid future-data
leakage in all other ratings. Measure player K/BB rate RMSE and binomial log
loss, league K/BB/HR/BABIP, runs/team-game, and team wins. Repeat across several
seasons and choose weight on training seasons, not final test seasons. Existing
historical league normalization can mask individual prediction errors.

No FanGraphs data are bundled and no real-data validation has been completed.
HR/FB, pitch arsenal matchups, SIERA and xFIP are future extensions, not part of
this implementation.
