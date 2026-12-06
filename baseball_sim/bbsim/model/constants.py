"""Shared constants for the model and engine."""

# Stage-1 plate appearance outcomes (order matters: arrays use this order)
PA_EVENTS = ("K", "BB", "HBP", "HR", "BIP")
K, BB, HBP, HR, BIP = range(5)

# Batted-ball types (non-HR balls in play)
BB_TYPES = ("GB", "LD", "FB", "PU")
GB, LD, FB, PU = range(4)

# Spray directions relative to the batter
SPRAY = ("pull", "cent", "oppo")

FIELD_POS = ("P", "C", "1B", "2B", "3B", "SS", "LF", "CF", "RF")
LINEUP_POS = ("C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH")
POS_NUM = {"P": 1, "C": 2, "1B": 3, "2B": 4, "3B": 5, "SS": 6, "LF": 7, "CF": 8, "RF": 9, "DH": 10}
OUTFIELD = ("LF", "CF", "RF")
INFIELD = ("1B", "2B", "3B", "SS")

# Batting counting-stat keys
BAT_KEYS = ("G", "PA", "AB", "H", "1B", "2B", "3B", "HR", "BB", "IBB", "HBP", "K", "SF", "SH",
            "GIDP", "SB", "CS", "R", "RBI")
# Pitching counting-stat keys
PIT_KEYS = ("G", "GS", "BF", "OUTS", "AB", "H", "1B", "2B", "3B", "HR", "BB", "IBB", "HBP", "K",
            "R", "ER", "W", "L", "SV", "HLD", "BS", "SVO", "NP", "WP", "BK", "SB", "CS", "GIDP",
            "GF", "SF", "SH")

# Linear weights (approx. 2023-2025 run environment) for wOBA-style ratings
WOBA_W = {"BB": 0.69, "HBP": 0.72, "1B": 0.88, "2B": 1.25, "3B": 1.59, "HR": 2.04}

# Stabilisation / regression constants, in PA (batters) or BF (pitchers) unless noted.
# Sources: Carleton / Pizza Cutter reliability work, Tango "The Book".
REG_BAT = {"K": 60, "BB": 120, "HBP": 240, "HR": 170, "BABIP": 820, "X2B": 300, "X3B": 600,
           "GB": 80, "LD": 600, "FB": 80, "PU": 200, "SPRAY": 100, "HARD": 80, "SB": 30}
REG_PIT = {"K": 70, "BB": 170, "HBP": 640, "HR": 1320, "BABIP": 2000, "X2B": 2000, "X3B": 2000,
           "GB": 70, "LD": 650, "FB": 70, "PU": 250, "SPRAY": 400, "HARD": 300, "SB": 60}
REG_FIELD_INN = 600.0       # innings of regression for fielding success-rate differential
REG_ERR_CH = 200.0          # chances of regression for error rate

# Out-of-position defensive penalty (success-rate differential) by position
OUT_OF_POS_PENALTY = {"C": -0.06, "SS": -0.035, "CF": -0.03, "2B": -0.025, "3B": -0.025,
                      "LF": -0.015, "RF": -0.015, "1B": -0.01, "P": 0.0, "DH": 0.0}

# Reasonable league defaults (used when no data has been downloaded)
DEFAULT_LEAGUE = {
    "pa": {"K": 0.222, "BB": 0.083, "HBP": 0.011, "HR": 0.030},
    "babip": 0.291,
    "x2b": 0.205,   # doubles share of non-HR hits
    "x3b": 0.017,   # triples share of non-HR hits
    "types": {"GB": 0.43, "LD": 0.205, "FB": 0.27, "PU": 0.095},
    "spray": {"pull": 0.38, "cent": 0.36, "oppo": 0.26},
    "hard": 0.385,
    "speed": 27.0,
    "np_pa": 3.90,
    "sb_att_pa": 0.045,
    "sb_succ": 0.78,
    "wp_pa": 0.0075,
}
