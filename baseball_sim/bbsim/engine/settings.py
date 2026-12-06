"""Simulation assumptions. Every modelling choice the GUI exposes lives here.

Settings can be saved/loaded as JSON presets. ``SETTING_INFO`` documents each
field (label, group, choices, help) and drives the GUI form automatically.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, fields
from pathlib import Path

COMBINE_METHODS = ("odds_ratio", "average", "weighted", "geometric", "batter", "pitcher", "league")
COMBINE_LABELS = {
    "odds_ratio": "Odds ratio / generalized Log5 (Tango)",
    "average": "Arithmetic mean of batter & pitcher",
    "weighted": "Weighted mean (batter weight)",
    "geometric": "Geometric mean (normalized)",
    "batter": "Batter only",
    "pitcher": "Pitcher only",
    "league": "League average only",
}


@dataclass
class SimSettings:
    # ---- how batter and pitcher distributions are combined ------------------------
    pa_method: str = "odds_ratio"          # K / BB / HBP / HR / ball-in-play
    pa_batter_weight: float = 0.5
    babip_method: str = "odds_ratio"       # hit probability on balls in play (target BABIP)
    babip_batter_weight: float = 0.65
    bb_method: str = "odds_ratio"          # ground ball / line drive / fly ball / popup mix
    bb_batter_weight: float = 0.55
    contact_method: str = "odds_ratio"     # hard-hit (95+ mph) probability
    contact_batter_weight: float = 0.6
    spray_method: str = "weighted"         # pull / center / opposite field
    spray_batter_weight: float = 0.85

    normalize_environment: bool = True     # rescale so league regulars reproduce the real run environment

    # ---- talent estimation ------------------------------------------------------
    regression_scale: float = 1.0          # 0 = raw stats, 1 = standard stabilisation, 2 = heavy
    regression_target: str = "blend"       # league | replacement | blend (by playing time)
    talent_sampling: bool = False          # draw true talent from posterior each replicate
    daily_form_sd: float = 0.0             # game-to-game hot/cold variation (multiplier SD)
    talent_source: str = "blend"           # stats | blend | projections (only matters once projections exist)
    projection_weight: float = 0.5         # weight of the projection in "blend" for an established player
    use_minors: bool = True                # include translated minor-league stats (MLEs)
    mle_weight: float = 1.0                # multiplier on the (already level-discounted) MLE playing time

    fg_discipline_weight: float = 0.0  # opt-in empirical K/BB shrinkage targets
    pitcher_k_regression_scale: float = 0.65  # multiplier on pitcher K regression only
    pitcher_hrfb_weight: float = 0.65  # blend a fly-ball conversion prior into HR talent
    historical_exposure_calibration: bool = True  # weight calibration by historical PA/BF when available

    # ---- platoon ----------------------------------------------------------------
    platoon_mode: str = "observed"         # none | league | observed (regressed)
    platoon_reg_pa: float = 600.0          # PA of regression for individual split skill

    # ---- parks ------------------------------------------------------------------
    park_effects: bool = True
    park_strength: float = 1.0
    park_by_hand: bool = True
    neutralize_home_park: bool = True      # strip half-season home-park bias from player stats
    turf_gb_bonus: float = 0.015           # extra hit probability on ground balls on turf

    # ---- balls in play / defense ----------------------------------------------------
    bip_model: str = "batted_ball"         # batted_ball | player_babip
    babip_anchor: float = 1.0              # 1 = reproduce matchup BABIP, 0 = pure batted-ball physics
    defense_weight: float = 1.0            # scale of fielder skill (OAA success-rate differential)
    errors: bool = True
    error_mult: float = 1.0
    speed_effects: bool = True             # sprint speed affects infield hits, triples, baserunning
    arm_effects: bool = True               # outfield arms affect extra-base advancement

    # ---- game context ---------------------------------------------------------------
    home_field_adv: float = 0.04          # relative boost to home batters' positive outcomes
    tto_penalty: bool = True
    tto_2nd: float = 0.025                 # 2nd time through order
    tto_3rd: float = 0.06                  # 3rd+ time through order
    fatigue_per_10: float = 0.03           # penalty per 10 pitches beyond a starter's limit

    # ---- rules & manager ---------------------------------------------------------------
    extra_inning_runner: bool = True
    max_innings: int = 25
    steals: bool = True
    steal_mult: float = 1.07  # calibrated attempt multiplier (2026 retrospective)
    steal_success_logit: float = -0.10  # calibrated adjustment to steal success log-odds
    advance_aggression: float = 0.80  # discretionary extra-base advancement multiplier
    wild_pitches: bool = True
    starter_pitch_mult: float = 1.0
    starter_hook_runs: int = 6
    max_times_through: int = 3             # pull starter before facing order this many +1 times (0 = off)
    reliever_max_pitches: int = 35
    use_closer: bool = True
    bullpen_fatigue: bool = True
    rest_day_prob: float = 0.04            # chance a regular sits on a given day (season sims)
    platoon_lineups: bool = True           # use the vs-LHP lineup against left-handed starters
    historical_deployment: bool = True  # use explicit per-game historical deployment if provided
    quota_playing_time: bool = False  # experimental exposure-budget allocation
    scenario_transactions: bool = False  # apply explicit dated roster scenarios
    contextual_actions: bool = False  # opt-in fitted conditional probability models
    projected_playing_time: bool = False  # soft starting-lineup quotas from projections
    stochastic_availability: bool = False  # simulated injury absences and reserve replacements
    injury_daily_prob: float = 0.0025  # scenario assumption per healthy player/game day
    injury_mean_days: float = 16.0

    # ---- optional learned game-action calibration
    action_calibration: bool = False
    action_k: float = 1.0
    action_bb: float = 1.0
    action_hr: float = 1.0
    action_babip: float = 1.0
    action_x2: float = 1.0
    action_x3: float = 1.0
    action_dp: float = 1.0

    # ---- logging ------------------------------------------------------------------------
    log_pbp: bool = False
    log_batted_balls: bool = False

    # -------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SimSettings":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path) -> "SimSettings":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def copy(self, **changes) -> "SimSettings":
        d = self.to_dict()
        d.update(changes)
        return SimSettings.from_dict(d)


# (label, group, kind, choices/range, help)
SETTING_INFO = {
    "pa_method": ("PA outcome combination", "Combination", "choice", COMBINE_METHODS,
                  "How batter and pitcher K/BB/HBP/HR/in-play rates are combined."),
    "pa_batter_weight": ("  batter weight (weighted)", "Combination", "float", (0, 1, 0.05), ""),
    "babip_method": ("Hit-on-contact (BABIP) combination", "Combination", "choice", COMBINE_METHODS,
                     "Combines batter and pitcher BABIP into the matchup target."),
    "babip_batter_weight": ("  batter weight (weighted)", "Combination", "float", (0, 1, 0.05), ""),
    "bb_method": ("Batted-ball type combination", "Combination", "choice", COMBINE_METHODS,
                  "GB/LD/FB/PU mix of the batter vs the pitcher."),
    "bb_batter_weight": ("  batter weight (weighted)", "Combination", "float", (0, 1, 0.05), ""),
    "contact_method": ("Contact quality combination", "Combination", "choice", COMBINE_METHODS,
                       "Hard-hit (95+ mph EV) probability."),
    "contact_batter_weight": ("  batter weight (weighted)", "Combination", "float", (0, 1, 0.05), ""),
    "spray_method": ("Spray direction combination", "Combination", "choice", COMBINE_METHODS,
                     "Pull/center/opposite tendency of batter vs pitcher."),
    "spray_batter_weight": ("  batter weight (weighted)", "Combination", "float", (0, 1, 0.05), ""),
    "normalize_environment": ("Normalize to league run environment", "Combination", "bool", None,
                              "Rescales K/BB/HBP/HR/BABIP so the rostered regulars reproduce the real league "
                              "rates (corrects for the selection of better-than-average players)."),
    "regression_scale": ("Regression to the mean (x stabilisation PA)", "Talent", "float", (0, 3, 0.1),
                         "0 = use raw stats, 1 = standard stabilisation points, >1 = more conservative."),
    "regression_target": ("Regression target", "Talent", "choice", ("blend", "league", "replacement"),
                          "Prior mean: league average, replacement level, or a blend by playing time."),
    "talent_sampling": ("Sample true talent from posterior (per replicate)", "Talent", "bool", None,
                        "Adds parameter uncertainty: each simulated season draws new 'true' rates."),
    "daily_form_sd": ("Daily form SD (hot/cold)", "Talent", "float", (0, 0.3, 0.01),
                      "Random game-level multiplier on each player's quality."),
    "talent_source": ("Talent source", "Talent", "choice", ("blend", "stats", "projections"),
                      "stats = regressed MLB (+ minor-league) stats only; projections = imported projections "
                      "(Steamer, ZiPS ...) where available; blend = mix of the two, leaning on the projection "
                      "for players with little history. Players without a projection always use stats."),
    "projection_weight": ("  projection weight (blend)", "Talent", "float", (0, 1, 0.05),
                          "Weight of the projection for an established player (300+ PA/BF). Players with less "
                          "history lean further toward the projection."),
    "use_minors": ("Use minor-league stats (MLEs)", "Talent", "bool", None,
                   "Add Triple-A ... Single-A stats translated to MLB-equivalents (league- and "
                   "level-adjusted, down-weighted) to each player's record."),
    "mle_weight": ("  minor-league weight", "Talent", "float", (0, 2, 0.1),
                   "Multiplier on the playing time credited to translated minor-league stats."),
    "pitcher_k_regression_scale": ("Pitcher K regression multiplier", "Talent", "float", (0, 2, 0.05), "Smaller values retain more observed pitcher strikeout skill."),
    "pitcher_hrfb_weight": ("Pitcher fly-ball HR prior", "Talent", "float", (0, 1, 0.05), "Blend HR/PA prior based on estimated fly-ball frequency; requires batted-ball profile."),
    "historical_exposure_calibration": ("Exposure-weighted calibration", "Talent", "bool", None, "Use scheduled historical starting lineups, fielders and eligible pitcher BF when deployment coverage is at least 95%; otherwise retain depth-chart calibration."),
    "fg_discipline_weight": ("FanGraphs discipline prior weight", "Talent", "float", (0, 1, 0.05),
                             "Opt-in: blend fitted FanGraphs K/BB priors into existing regression targets; requires imported data."),
    "platoon_mode": ("Platoon (L/R) handling", "Platoon", "choice", ("observed", "league", "none"),
                     "observed = player's own regressed splits; league = league-average platoon effect."),
    "platoon_reg_pa": ("Split regression PA", "Platoon", "float", (0, 3000, 50), ""),
    "park_effects": ("Use park factors", "Parks", "bool", None, ""),
    "park_strength": ("Park factor strength", "Parks", "float", (0, 2, 0.05), ""),
    "park_by_hand": ("Handedness-specific park factors", "Parks", "bool", None, ""),
    "neutralize_home_park": ("Neutralize players' home-park stats", "Parks", "bool", None, ""),
    "turf_gb_bonus": ("Turf ground-ball hit bonus", "Parks", "float", (0, 0.05, 0.005), ""),
    "bip_model": ("Ball-in-play model", "Balls in play", "choice", ("batted_ball", "player_babip"),
                  "batted_ball: type + direction + contact + fielder decides hit/out. "
                  "player_babip: matchup BABIP only (defense ignored)."),
    "babip_anchor": ("BABIP anchoring (0 = pure batted-ball)", "Balls in play", "float", (0, 1, 0.05),
                     "1 = scale batted-ball hit rates to the matchup's combined BABIP."),
    "defense_weight": ("Fielder skill weight", "Balls in play", "float", (0, 3, 0.1), ""),
    "errors": ("Fielding errors", "Balls in play", "bool", None, ""),
    "error_mult": ("Error rate multiplier", "Balls in play", "float", (0, 3, 0.1), ""),
    "speed_effects": ("Sprint speed effects", "Balls in play", "bool", None, ""),
    "arm_effects": ("Outfield arm effects", "Balls in play", "bool", None, ""),
    "home_field_adv": ("Home-field advantage", "Context", "float", (0, 0.1, 0.005), ""),
    "tto_penalty": ("Times-through-order penalty", "Context", "bool", None, ""),
    "tto_2nd": ("  2nd time through", "Context", "float", (0, 0.2, 0.005), ""),
    "tto_3rd": ("  3rd+ time through", "Context", "float", (0, 0.3, 0.005), ""),
    "fatigue_per_10": ("Fatigue per 10 pitches over limit", "Context", "float", (0, 0.2, 0.005), ""),
    "extra_inning_runner": ("Extra-inning runner on 2nd", "Rules & manager", "bool", None, ""),
    "max_innings": ("Max innings (tie after)", "Rules & manager", "int", (9, 50, 1), ""),
    "steals": ("Stolen bases", "Rules & manager", "bool", None, ""),
    "steal_mult": ("Steal attempt multiplier", "Rules & manager", "float", (0, 3, 0.01), ""),
    "steal_success_logit": ("Steal success log-odds adjustment", "Rules & manager", "float", (-1, 1, 0.01), "Zero is neutral; negative values reduce success odds."),
    "advance_aggression": ("Extra-base advancement multiplier", "Rules & manager", "float", (0, 2, 0.01), "Scales discretionary attempts on singles and doubles."),
    "quota_playing_time": ("Quota-based lineup allocation", "Rules & manager", "bool", None, "Experimental: allocate nine starting slots using projected exposure deficits."),
    "scenario_transactions": ("Dated roster scenarios", "Rules & manager", "bool", None, "Apply explicit scenario moves stored in the league; not future forecasts."),
    "contextual_actions": ("Conditional action model", "Score calibration", "bool", None, "Use validated action-specific logistic corrections in the league."),
    "projected_playing_time": ("Projected playing time", "Rules & manager", "bool", None, "Allocate lineup starts from projected games and position-capable backups."),
    "stochastic_availability": ("Stochastic injury availability", "Rules & manager", "bool", None, "Simulate multi-game absences with same-club reserve replacements."),
    "injury_daily_prob": ("Injury probability per game day", "Rules & manager", "float", (0, .02, .0005), "Scenario assumption, not a validated medical estimate."),
    "injury_mean_days": ("Mean injury duration (days)", "Rules & manager", "float", (3, 60, 1), "Scenario assumption; durations capped at 90 days."),
    "historical_deployment": ("Historical game deployment", "Rules & manager", "bool", None, "Use imported actual starting lineups and game-specific staff; retrospective only."),
    "wild_pitches": ("Wild pitches / passed balls", "Rules & manager", "bool", None, ""),
    "starter_pitch_mult": ("Starter pitch-limit multiplier", "Rules & manager", "float", (0.5, 1.5, 0.05), ""),
    "starter_hook_runs": ("Pull starter after runs allowed", "Rules & manager", "int", (2, 15, 1), ""),
    "max_times_through": ("Max times through order for SP (0=off)", "Rules & manager", "int", (0, 5, 1), ""),
    "reliever_max_pitches": ("Reliever pitch limit", "Rules & manager", "int", (10, 80, 1), ""),
    "use_closer": ("Closer in save situations", "Rules & manager", "bool", None, ""),
    "bullpen_fatigue": ("Bullpen/rotation rest rules (seasons)", "Rules & manager", "bool", None, ""),
    "rest_day_prob": ("Regulars' rest-day probability", "Rules & manager", "float", (0, 0.2, 0.01), ""),
    "platoon_lineups": ("Separate lineup vs LHP", "Rules & manager", "bool", None, ""),
    "action_calibration": ("Enable learned action weights", "Score calibration", "bool", None, "Apply bounded learned action multipliers before sampling events; does not alter scores after play."),
    "action_k": ("Strikeout odds multiplier", "Score calibration", "float", (0.7, 1.3, 0.01), ""),
    "action_bb": ("Walk odds multiplier", "Score calibration", "float", (0.7, 1.3, 0.01), ""),
    "action_hr": ("Home-run odds multiplier", "Score calibration", "float", (0.7, 1.3, 0.01), ""),
    "action_babip": ("Hit-on-contact odds multiplier", "Score calibration", "float", (0.7, 1.3, 0.01), ""),
    "action_x2": ("Double probability multiplier", "Score calibration", "float", (0.7, 1.3, 0.01), ""),
    "action_x3": ("Triple probability multiplier", "Score calibration", "float", (0.7, 1.3, 0.01), ""),
    "action_dp": ("Ground-ball double-play multiplier", "Score calibration", "float", (0.7, 1.3, 0.01), ""),
    "log_pbp": ("Log play-by-play", "Logging", "bool", None, "Large for seasons."),
    "log_batted_balls": ("Log every batted ball (spray charts)", "Logging", "bool", None, ""),
}

GUI_RECOMMENDED = "Recommended (validated, league-aware)"

def gui_defaults(league=None):
    """Best tested win-MAE configuration, conditional on available league inputs.

    Only a complete-enough internally generated forecast for this target
    qualifies for the exact forecast configuration tested in 2026.
    Never download data or overwrite a saved/user-edited preset here.
    """
    base = SimSettings(talent_source="stats", use_minors=False, historical_deployment=False)
    if league is None:
        return base, "Historical-stat fallback; load or generate a forecast league."
    if league.schedule and sum(bool(g.get("deployment")) for g in league.schedule) >= .95*len(league.schedule):
        return base.copy(historical_deployment=True), "Historical replay: observed deployment (not a forecast)."
    meta = league.meta.get("historical_forecast", {})
    active = [league.players[pid] for t in league.teams.values() for pid in t.roster if pid in league.players]
    def coverage(kind):
        ps = [p for p in active if p.is_pitcher or p.bf>0] if kind=="pit" else [p for p in active if not p.is_pitcher or p.pa>0]
        nkey = "BF" if kind=="pit" else "PA"
        return sum(p.proj.get(kind,{}).get(nkey,0)>0 and p.proj.get("provenance",{}).get(kind,{}).get("target")==league.season for p in ps)/max(1,len(ps))
    if (meta.get("target")==league.season and meta.get("through")==league.season-1
        and min(coverage("bat"),coverage("pit"))>=.8):
        return base.copy(talent_source="projections",projected_playing_time=True,
                         stochastic_availability=True), "Forecast: best tested win MAE (7.25 in 2026 holdout)."
    # The pre-validation settings won the fixed-roster win-MAE comparison
    # (7.58 vs 7.94). Keep current engine and explicitly disable those adjustments.
    return base.copy(historical_exposure_calibration=False,pitcher_k_regression_scale=1.,
                     pitcher_hrfb_weight=0.,steal_mult=1.,steal_success_logit=0.,
                     advance_aggression=1.), "Historical-stat fallback: best tested fixed-roster win MAE (7.58). Generate forecasts for the recommended forecast mode."

PRESETS = {
    GUI_RECOMMENDED: {},
    "Classic Log5, raw stats": {"regression_scale": 0.0, "platoon_mode": "none", "neutralize_home_park": False,
                                "bip_model": "player_babip"},
    "Simple average of batter & pitcher": {"pa_method": "average", "babip_method": "average",
                                           "bb_method": "average", "contact_method": "average"},
    "Batter-dominant (70/30)": {m: "weighted" for m in ("pa_method", "babip_method", "bb_method",
                                                        "contact_method")} |
                               {w: 0.7 for w in ("pa_batter_weight", "babip_batter_weight",
                                                 "bb_batter_weight", "contact_batter_weight")},
    "Pitcher-dominant (30/70)": {m: "weighted" for m in ("pa_method", "babip_method", "bb_method",
                                                         "contact_method")} |
                                {w: 0.3 for w in ("pa_batter_weight", "babip_batter_weight",
                                                  "bb_batter_weight", "contact_batter_weight")},
    "Pure batted-ball physics + defense": {"babip_anchor": 0.0, "defense_weight": 1.5},
    "Neutral environment (no park/platoon/HFA)": {"park_effects": False, "platoon_mode": "none",
                                                  "home_field_adv": 0.0},
    "High uncertainty (talent sampling + form)": {"talent_sampling": True, "daily_form_sd": 0.08},
    "Old-school rules (no ghost runner, starters go deep)": {"extra_inning_runner": False,
                                                             "starter_pitch_mult": 1.2,
                                                             "max_times_through": 0},
    "Standard engine defaults (odds ratio, regressed, park & platoon)": {},
}


def preset(name: str) -> SimSettings:
    return SimSettings().copy(**PRESETS.get(name, {}))
