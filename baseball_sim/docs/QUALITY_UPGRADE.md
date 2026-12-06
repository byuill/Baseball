# Simulator quality upgrade

Five changes:

1. Weighted iterative PA calibration, with bounded relative odds multipliers
   (0.7–1.3). Corrects the normalization interaction; targets outside those
   bounds remain approximate. Reliever weighting is deduplicated.
2. Regress observed pitcher BABIP splits toward the existing handedness prior
   (only in observed mode). Use valid AB/K/HR/SF/H data; missing splits fall back.
3. Use one jointly normalized extra-base-hit function for matchup analysis and
   game generation, with the soft-grounder infield-single probability included
   in the analytics. Walk-off scoring still follows the game rules.
4. Normalize pitch outcome multipliers against matchup probabilities and
   enforce legal minimum pitches for strikeouts and walks. Discrete rounding
   and minimum clipping mean the expected NP/PA may still differ slightly.
5. Add chronological next-season evaluation of FanGraphs empirical K/BB priors.
   Report weighted RMSE and binomial log loss, on the same eligible players,
   for weights 0, 0.25, 0.5, 0.75, and 1.0. This is a ratings-only diagnostic,
   not a full-season simulator hindcast; holdout metrics never train models.

Example:
    python -m bbsim.data.fangraphs_advanced --season 2025 --bat bat_2025.csv --holdout-season 2026 --holdout-bat bat_2026.csv

Include --crosswalk ids.csv when needed. Use separate single-season exports.
Do not optimize a final production weight using the final test season. Repeat
on multiple chronological training/validation pairs. Real FanGraphs data are
not bundled, and the feature remains opt-in.

## QA
    QT_QPA_PLATFORM=offscreen python -m pytest -q
    python -m compileall -q bbsim tests tools

Run from baseball_sim. The GitHub Actions workflow installs Qt and runs the
full offline suite. Real-data calibration still needs historical exports and
league files. Existing simulation seeds remain deterministic within the new
version, but numeric results can differ from previous versions.
