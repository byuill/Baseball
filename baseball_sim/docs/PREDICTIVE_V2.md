# Predictive accuracy v2

## What is new

All new gameplay mechanisms are optional; the previously validated GUI recommended preset remains unchanged. The prior 2023–2026 action-weight experiment selected the neutral baseline (no accepted learned weights). Its reproducible workflow and source code are included.

### 1. Player deployment

Enable Projected playing time and Quota-based lineup allocation under Rules & manager. The new allocator normalizes each active roster's projected starts to nine lineup slots per game, caps starts at the season length and uses cumulative exposure deficits, batting ability and positional feasibility to choose substitutions. Existing stochastic injuries and reserve replacements can be enabled independently. This is not a fitted injury or trade forecast.

Enable Dated roster scenarios to apply user-supplied hypothetical moves during a chronologically sorted season. Add entries to the league JSON metadata, for example:

    "scenario_moves": [
      {"date":"2027-07-31","pid":12345,"from":"NYY","to":"BOS"},
      {"date":"2027-07-31","pid":67890,"from":"BOS","to":"NYY"}
    ]

Player IDs must exist in the database. Null club denotes free agency. Same-day moves are atomic; invalid resulting rosters are rejected. Existing MLE players may be used as reserve promotions when present; new minor-league records are not automatically acquired by this feature. No simulated trades or future free-agent signings are claimed. Frozen historical game-day deployment is incompatible with these scenarios. Season output now records independent club batting/pitching counts and reconciles run totals to standings, rather than relying on a player's last club for attribution.

### 2. Outcome-specific ensemble

Fit nonnegative, sum-to-one weights on chronological archived preseason predictions with columns year,kind,pid,outcome,exposure,observed and one column per projection system. Rates are fractions. Each outcome fit uses at least two training years and a later validation year; it reverts to equal weights if validation RMSE is not improved.

    python -m bbsim.data.ensemble --csv archives.csv --systems historical_forecast steamer zips --validation-year 2025 --output ensemble.json

Then import dated archives with the existing preseason command plus --ensemble-report ensemble.json. The validated report must predate the target year. Missing systems are handled by renormalizing available weights. Existing Talent sampling controls remain available to represent per-replicate player uncertainty. External archive data are not bundled or inferred from live projections.

### 3. Contextual action corrections

Fit separate regularized logistic models for eligible steal attempts, steal success, discretionary advancement and ground-ball double plays. Input CSV columns: year,action,baseline,success,outs,inning,margin,speed,arm,hard. Baseline is the unmodified engine probability at the eligible opportunity. Margin is batting-team lead, speed is the engine's speed_f value, arm is catcher adjustment for steals or outfielder arm z-score for advancement, and hard is binary (double plays). Other unused predictors should be zero. The operator must construct chronological feature rows without using the outcome of the event as a predictor. Each fit needs two earlier years and a validation year; only improved held-out log loss enables a correction.

    python -m bbsim.engine.context_model --csv eligible_actions.csv --validation-year 2025 --league forecast_2026.json.gz --output contextual_2026.json.gz

Load the resulting league and enable Conditional action model. No fitted MLB coefficients ship with this version. Pitch-arsenal, exit-velocity/launch-angle and relief-leverage learners remain future extensions; the engine retains its existing mechanisms for these outcomes.

### 4. Bayesian score optimization

Select Bayesian (local search) in Score calibration, or use --method bayesian on the CLI. The new NumPy Gaussian-process surrogate uses a lower confidence bound, narrower parameter bounds, coordinate perturbations and higher replication of shortlisted candidates. For a meaningful sensitivity screen use at least 21 candidates; more than 21 are needed for multivariate GP proposals. It evaluates the locked candidate on later seasons and retains the existing acceptance gate. The legacy ridge optimizer is still selectable. No new learned weights are applied by default.

### 5. Multi-season benchmark

    python -m bbsim.engine.rolling_benchmark --manifest calibration/manifest.json --output benchmark.json --reps 10

Compares recommended settings with optional quota allocation on frozen preseason leagues, with common seeds, club RS/RA/W statistics, score distributions, action-rate errors and paired weekly-block bootstrap intervals for score MSE differences. The interval measures game-block sampling variability conditional on these Monte Carlo draws, not full parameter uncertainty. Replicate scoring variation is reported separately. The historical 2023–2026 samples were previously used in development, and cannot constitute an untouched final holdout. Only a future season with frozen settings can serve that purpose.

All options require independent predictive validation before changing the recommended preset. The external ensemble and context feature archive preparation, statistically fitted transaction/medical models and pitch-level learners are not included in this release.
