# Recommended GUI defaults and optional score calibration

## GUI defaults

The Assumptions tab opens in **Recommended (validated, league-aware)** mode.
It uses the current engine and chooses one of three settings configurations:
- An internally generated forecast for the league's target season, with at
  least 80% active batting and pitching projection coverage: projections,
  projected playing time, stochastic availability, no target-year deployments,
  no MLEs (2026 win MAE 7.25; the best tested forecast configuration).
- A schedule with at least 95% actual game-day deployment coverage: historical
  replay, statistical talent, no MLEs. This is not a forecast.
- Otherwise: historical-statistics fallback, the prior configuration that had
  7.58 win MAE versus 7.94 for the validation-driven fixed-roster configuration.
  The newer fixed-roster configuration had better aggregate scoring accuracy,
  so this choice prioritizes team wins, not every individual metric.

These comparisons were on 2026, which has already informed model development.
No claim of universal optimality is made. The GUI never silently downloads
forecasts or substitutes live projections for an archive. The Data tab button
Generate historical forecasts prepares a new unsaved league from earlier
stats. Existing projections are retained; an incomplete or mismatched forecast
falls back to stats. Custom assumptions and loaded presets persist through
league changes; Reset defaults restores automatic mode. Programmatic
SimSettings defaults remain unchanged apart from the new disabled feature.

## Optional supervised simulation-based calibration

The Score calibration tab uses an initial random design and a regularized
quadratic ridge-regression surrogate to propose bounded parameter candidates.
The actual baseball engine evaluates every candidate using the same seed
sequence, with earlier seasons only. The surrogate learns the relationship
between action weights and simulation loss; it is not a neural score predictor.
The best training candidate is locked before later-season evaluation. A report
can be applied only if both held-out marginal score CRPS and mean-score RMSE
improve and action-rate error does not exceed baseline by more than 10%.
The gate is not a statistical significance test.

Parameters: strikeout/walk/HR relative odds, BABIP odds, doubles/triples
conditional probabilities, ground-ball double plays, stolen-base attempt and
success, and discretionary advancement. The first seven are bounded
0.7–1.3; steal attempts/advancement multiply base assumptions by 0.7–1.3,
success log-odds receives an additive shift of -0.25 to +0.25. Probabilities
remain normalized or bounded by the underlying game engine. Scores and
box-score accounting are never overwritten after play.

Training objective = CRPS + 0.25*score RMSE + 0.4*absolute run bias +
2*mean squared relative action-rate error, averaged by season; a small
regularization term favors weights near neutral. CRPS is the empirical marginal
score distribution loss, not exact-score hit rate or joint score likelihood.
Use more candidates and replications for serious calibration, and reserve a
separate untouched season for final evaluation. Repeated tuning on the same
validation seasons invalidates independent validation. No learned MLB weights
are bundled; this feature is off by default.

## Prepare training data

Use at least two training seasons and one later validation season, all with the
same recommended base mode (forecast or statistical). Each frozen league must
contain only pre-target-year player inputs, correct historical roster snapshots,
and the complete target-year schedule with game IDs but no realized lineups,
scores or pitcher deployments. Projection provenance must be present.
The attestation is the operator's statement, not cryptographic proof that all
historical inputs were available. Current data must not be presented as archives.

From baseball_sim, for each frozen league:

    python tools/prepare_score_sample.py --league frozen_2023.json.gz --year 2023 --cutoff 2022-12-31 --out calibration --attest-preseason

This exports observed scores and season-wide action rates from MLB Stats API
without changing the league. Repeat with the appropriate frozen 2024 and 2025
leagues. Combine the generated sample objects into one JSON manifest:

    {"train": [<sample_2023 object>, <sample_2024 object>],
     "validation": [<sample_2025 object>]}

Keep the manifest in the same folder as the sample JSON/CSV files so their
relative paths resolve. The sample schema is year, league, scores, cutoff,
preseason_inputs_attested and actions (K, BB, HR, BABIP as fractions; 2B, 3B,
SB, CS, GIDP per team-game). The scores CSV columns are pk,away,home,
away_runs,home_runs. Observed IDs and team assignments must exactly match the
league schedule.

In GUI choose the manifest in Score calibration, configure candidates and
replicates, then Train and validate. Save the report and apply only if it
passes; the compatible recommended base replaces custom assumptions only
when Apply validated weights is explicitly clicked. Save assumptions to keep
the settings or Reset defaults to return to the ordinary model.

CLI equivalent:

    python -m bbsim.engine.score_calibration --manifest calibration/manifest.json --output calibration/report.json --candidates 16 --reps 3

16 candidates x 3 reps x 2 training seasons is already 96 simulated seasons,
plus validation. This is an offline training process; the GUI uses a worker
thread and can cancel between or during season runs. Increasing repetitions
reduces Monte Carlo noise. Score improvement on observed matches cannot be
guaranteed and actual individual scores have substantial irreducible variance.
