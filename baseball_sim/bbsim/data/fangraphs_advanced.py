"""Optional FanGraphs plate-discipline priors for the PA-level simulator.

Import one MLB season at a time from user-exported leaderboards. Do not scrape
FanGraphs. Fit cross-player ridge models, excluding each player's own outcome
from their fitted prior. These are empirical shrinkage targets, not independent
observations or validated next-season forecasts.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from ..model.league import League

CORE = ("O-Swing%", "Z-Swing%", "O-Contact%", "Z-Contact%", "Zone%", "SwStr%")
PITCH_QUALITY = ("Stuff+", "Location+")
FEATURES = CORE + PITCH_QUALITY
MIN_ROWS = 60
RIDGE = 20.0


def number(value):
    try:
        x = float(str(value).strip().replace(",", ""))
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def rate(value):
    """CSV percentages may be strings like 22.3% or fractions like 0.223."""
    raw = str(value).strip()
    x = number(raw.rstrip("%"))
    if x is None:
        return None
    if raw.endswith("%") or x > 1:
        x /= 100
    return x if 0 <= x <= 1 else None


def player_id(value):
    n = number(value)
    return int(n) if n is not None and n > 0 and n.is_integer() else None


def _read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return [{str(k).strip(): v for k, v in row.items() if k is not None}
                for row in csv.DictReader(stream)]


def read_rows(path, kind, season, crosswalk=None):
    if kind not in ("bat", "pit"):
        raise ValueError("kind must be bat or pit")
    mapping = {}
    if crosswalk:
        for row in _read(crosswalk):
            fg = str(row.get("key_fangraphs", "")).strip()
            mid = player_id(row.get("key_mlbam"))
            if fg and mid:
                if fg in mapping and mapping[fg] != mid:
                    raise ValueError(f"Ambiguous FanGraphs ID {fg} in crosswalk")
                mapping[fg] = mid
    result = {}
    skipped = 0
    for row in _read(path):
        row_season = number(row.get("Season") or row.get("season"))
        if row_season is not None and row_season != season:
            raise ValueError("CSV contains a different season; export one season at a time")
        mid = next((m for k in ("MLBAMID", "xMLBAMID", "mlbam_id", "key_mlbam", "mlb_id")
                    if (m := player_id(row.get(k))) is not None), None)
        if mid is None:
            fg = next((str(row[k]).strip() for k in ("PlayerId", "playerid", "IDfg", "key_fangraphs")
                       if row.get(k)), "")
            mid = mapping.get(fg)
        n = number(row.get("PA") if kind == "bat" else row.get("TBF") or row.get("BF"))
        if mid is None or n is None or n <= 0:
            skipped += 1
            continue
        if mid in result:
            raise ValueError(f"Duplicate MLBAM ID {mid}; export full-season player totals, not team splits")
        metrics = {}
        for key in FEATURES:
            x = number(row.get(key)) if key in PITCH_QUALITY else rate(row.get(key))
            if x is not None and (key not in PITCH_QUALITY or 20 <= x <= 250):
                metrics[key] = x
        for key in ("K", "BB"):
            count = number(row.get("SO") or row.get("K")) if key == "K" else number(row.get("BB"))
            x = count / n if count is not None else rate(row.get(key + "%"))
            if x is not None and 0 <= x <= 1:
                metrics[key] = x
        result[mid] = {"n": n, "metrics": metrics}
    if not result:
        raise ValueError("No usable rows; include MLBAMID or supply a FanGraphs-to-MLBAM crosswalk, and PA/TBF")
    return result, skipped


def fit_priors(rows, kind):
    """Fit weighted logit ridge; evaluate exact leave-one-out predictions.

    Only models outperforming the leave-one-out league intercept are accepted.
    Optional pitch-quality features require adequate complete-case coverage.
    """
    out = {pid: {} for pid in rows}
    diagnostics = {}
    for target in ("K", "BB"):
        feats = CORE
        if kind == "pit":
            n_full = sum(all(k in d["metrics"] for k in CORE + PITCH_QUALITY + (target,))
                         for d in rows.values())
            if n_full >= MIN_ROWS and n_full >= .8 * len(rows):
                feats = CORE + PITCH_QUALITY
        ids = [pid for pid, d in rows.items() if d["n"] >= 30
               and all(k in d["metrics"] for k in feats + (target,))]
        if len(ids) < MIN_ROWS:
            diagnostics[target] = {"accepted": False, "reason": "insufficient complete rows", "n": len(ids)}
            continue
        raw = np.array([[rows[pid]["metrics"][k] for k in feats] for pid in ids])
        y_rate = np.array([rows[pid]["metrics"][target] for pid in ids])
        y = np.log(np.clip(y_rate, .001, .999) / np.clip(1 - y_rate, .001, .999))
        weights = np.array([min(rows[pid]["n"], 600) / 300 for pid in ids])
        mean = np.average(raw, axis=0, weights=weights)
        sd = np.sqrt(np.average((raw - mean)**2, axis=0, weights=weights))
        sd = np.maximum(sd, 1e-6)
        X = np.column_stack((np.ones(len(ids)), (raw - mean) / sd))
        penalty = np.diag([0.] + [RIDGE] * len(feats))
        inv = np.linalg.inv(X.T @ (weights[:, None] * X) + penalty)
        coef = inv @ (X.T @ (weights * y))
        h = weights * np.einsum("ij,jk,ik->i", X, inv, X)
        pred = X @ coef
        loo = y - (y - pred) / np.maximum(1 - h, 1e-8)
        logistic = lambda a: 1 / (1 + np.exp(-np.clip(a, -30, 30)))
        loo_rate = logistic(loo)
        baseline = (np.sum(weights * y_rate) - weights * y_rate) / (weights.sum() - weights)
        mse = float(np.average((loo_rate - y_rate)**2, weights=weights))
        base_mse = float(np.average((baseline - y_rate)**2, weights=weights))
        accepted = mse < base_mse
        diagnostics[target] = {"accepted": accepted, "n": len(ids), "features": list(feats),
                               "loo_rmse": math.sqrt(mse), "baseline_rmse": math.sqrt(base_mse)}
        if accepted:
            for pid, val in zip(ids, loo_rate):
                out[pid][target] = float(val)
            # For small samples excluded from training, use full-fit predictions.
            for pid, d in rows.items():
                if pid not in ids and all(k in d["metrics"] for k in feats):
                    z = (np.array([d["metrics"][k] for k in feats]) - mean) / sd
                    out[pid][target] = float(logistic(coef[0] + z @ coef[1:]))
    return out, diagnostics


def apply_advanced(league, path, kind, season, crosswalk=None):
    rows, skipped = read_rows(path, kind, season, crosswalk)
    priors, diagnostics = fit_priors(rows, kind)
    # Replace the selected role only; do not silently retain stale records.
    for p in league.players.values():
        p.fg_advanced.pop(kind, None)
    matched = used = 0
    for pid, row in rows.items():
        p = league.players.get(pid)
        if p is None or p.synthetic:
            continue
        matched += 1
        p.fg_advanced[kind] = {"season": season, "n": row["n"],
                               "metrics": row["metrics"], "prior": priors[pid]}
        used += bool(priors[pid])
    report = {"season": season, "rows": len(rows), "skipped": skipped,
              "matched": matched, "with_prior": used, "models": diagnostics}
    league.meta.setdefault("fangraphs_advanced", {})[kind] = report
    return report


def discipline_prior(player, kind, outcome, base, divisor, weight):
    """Replace a fraction of the existing shrinkage target, not the observed rate."""
    if weight <= 0 or outcome not in ("K", "BB") or player.synthetic:
        return base
    data = player.fg_advanced.get(kind, {})
    predicted = data.get("prior", {}).get(outcome)
    n = data.get("n", 0)
    if not isinstance(predicted, (float, int)) or not math.isfinite(predicted) or not 0 <= predicted <= 1 or n <= 0:
        return base
    w = min(max(weight, 0), 1) * n / (n + 150)
    neutral = min(max(predicted / max(divisor, 1e-6), .001), .999)
    return (1 - w) * base + w * neutral


def evaluate_next_season(train, holdout, kind):
    """Compare forecast K/BB rates on a strictly later, untouched season.

    The blend grid is diagnostic; do not choose a final production weight
    using the same holdout on which performance is reported.
    """
    priors, models = fit_priors(train, kind)
    result = {"training_models": models, "outcomes": {}}
    for outcome, k in (("K", 60 if kind == "bat" else 70),
                       ("BB", 120 if kind == "bat" else 170)):
        eligible = [(pid, row) for pid, row in train.items()
                    if outcome in row["metrics"] and pid in holdout
                    and outcome in holdout[pid]["metrics"] and outcome in priors[pid]]
        if not eligible:
            result["outcomes"][outcome] = {"players": 0}
            continue
        # Historical league rate uses training rows only.
        observed = [row for row in train.values() if outcome in row["metrics"]]
        lg = sum(row["n"] * row["metrics"][outcome] for row in observed) / sum(row["n"] for row in observed)
        forecasts = {}
        total_n = sum(holdout[pid]["n"] for pid, _ in eligible)
        for alpha in (0., .25, .5, .75, 1.):
            squared = logloss = 0.
            for pid, row in eligible:
                n = row["n"]
                w = alpha * n / (n + 150)
                prior = (1 - w) * lg + w * priors[pid][outcome]
                prediction = (n * row["metrics"][outcome] + k * prior) / (n + k)
                prediction = min(max(prediction, 1e-6), 1 - 1e-6)
                future = holdout[pid]
                y = future["metrics"][outcome]
                exposure = future["n"]
                squared += exposure * (prediction - y)**2
                logloss -= exposure * (y * math.log(prediction) + (1 - y) * math.log1p(-prediction))
            forecasts[str(alpha)] = {"rmse": math.sqrt(squared / total_n),
                                     "log_loss": logloss / total_n}
        result["outcomes"][outcome] = {"players": len(eligible), "holdout_pa_bf": total_n,
                                       "weight_grid": forecasts}
    return result


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--league")
    parser.add_argument("--output")
    parser.add_argument("--holdout-season", type=int)
    parser.add_argument("--holdout-bat")
    parser.add_argument("--holdout-pit")
    parser.add_argument("--season", required=True, type=int)
    parser.add_argument("--bat")
    parser.add_argument("--pit")
    parser.add_argument("--crosswalk")
    args = parser.parse_args()
    if not (args.bat or args.pit):
        parser.error("provide --bat and/or --pit")
    if args.holdout_season is not None:
        if args.holdout_season <= args.season:
            parser.error("holdout season must be later than training season")
        if not (args.holdout_bat or args.holdout_pit):
            parser.error("provide holdout batting and/or pitching CSV")
        for kind in ("bat", "pit"):
            path, future_path = getattr(args, kind), getattr(args, "holdout_" + kind)
            if not future_path:
                continue
            if not path:
                parser.error("a holdout CSV requires its matching training CSV")
            if Path(path).resolve() == Path(future_path).resolve():
                parser.error("training and holdout must be separate files")
            train, _ = read_rows(path, kind, args.season, args.crosswalk)
            holdout, _ = read_rows(future_path, kind, args.holdout_season, args.crosswalk)
            print(json.dumps({"kind": kind, "training_season": args.season,
                              "holdout_season": args.holdout_season,
                              **evaluate_next_season(train, holdout, kind)}, indent=2))
        return
    if not args.league or not args.output:
        parser.error("--league and --output are required for league enrichment")
    if Path(args.league).resolve() == Path(args.output).resolve():
        parser.error("use a new output league path")
    league = League.load(args.league)
    for kind in ("bat", "pit"):
        path = getattr(args, kind)
        if path:
            print(json.dumps(apply_advanced(league, path, kind, args.season, args.crosswalk), indent=2))
    league.save(args.output)


if __name__ == "__main__":
    main()
