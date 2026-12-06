"""Player record: raw (counting) statistics plus Statcast profiles.

Ratings are *not* stored on the player; they are derived at simulation time from
these counts by :mod:`bbsim.engine.ratings`, so that every modelling assumption
(regression strength, platoon handling, park neutralisation ...) can be changed
from the GUI without rebuilding the database.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict
from typing import Optional

from .constants import WOBA_W


def _ip_str(outs: float) -> str:
    outs = int(round(outs))
    return f"{outs // 3}.{outs % 3}"


@dataclass
class Player:
    id: int
    name: str
    pos: str = "DH"                 # primary position (P, C, 1B ... DH, TWP)
    bats: str = "R"                 # L / R / S
    throws: str = "R"               # L / R
    age: Optional[int] = None
    orig_team: Optional[str] = None  # team abbreviation the stats were compiled for
    synthetic: bool = False
    # batting counts: {"all": {...}, "vL": {...}, "vR": {...}}   (vL = vs left-handed pitchers)
    batting: dict = field(default_factory=dict)
    # pitching counts: {"all": {...}, "vL": {...}, "vR": {...}}  (vL = vs left-handed batters)
    pitching: dict = field(default_factory=dict)
    # Statcast batted-ball profile as hitter / as pitcher (fractions 0..1, n = batted balls)
    bb_bat: dict = field(default_factory=dict)
    bb_pit: dict = field(default_factory=dict)
    speed: Optional[float] = None    # sprint speed ft/s
    # fielding by position: {"SS": {"inn":..,"ch":..,"e":..,"oaa":..,"srd":..,"arm":..}, ...}
    fielding: dict = field(default_factory=dict)
    notes: str = ""
    # imported projections: {"system": "steamer", "team": "NYY", "bat": {PA, H, HR ...}, "pit": {BF, IP ...}}
    proj: dict = field(default_factory=dict)
    # minor-league stats translated to MLB-equivalent, already weighted (see bbsim.data.minors)
    mle_bat: dict = field(default_factory=dict)
    mle_pit: dict = field(default_factory=dict)
    mle_info: dict = field(default_factory=dict)    # raw PA/BF by "level season", for display
    fg_advanced: dict = field(default_factory=dict)  # historical FanGraphs metrics and empirical priors

    # ------------------------------------------------------------------ helpers
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Player":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)

    def clone(self, new_id: int, new_name: Optional[str] = None) -> "Player":
        p = copy.deepcopy(self)
        p.id = new_id
        if new_name:
            p.name = new_name
        return p

    @property
    def is_pitcher(self) -> bool:
        return self.pos in ("P", "SP", "RP", "TWP")

    @property
    def pa(self) -> float:
        return float(self.batting.get("all", {}).get("PA", 0) or 0)

    @property
    def bf(self) -> float:
        return float(self.pitching.get("all", {}).get("BF", 0) or 0)

    def positions(self, min_inn: float = 1.0) -> list:
        """Positions with fielding experience, most innings first."""
        items = [(v.get("inn", 0) or 0, k) for k, v in self.fielding.items() if (v.get("inn", 0) or 0) >= min_inn]
        return [k for _, k in sorted(items, reverse=True)]

    # --------------------------------------------------------- display summaries
    def batting_line(self, split: str = "all") -> dict:
        return batting_line(self.batting.get(split, {}))

    def pitching_line(self, split: str = "all") -> dict:
        return pitching_line(self.pitching.get(split, {}))


def batting_line(c: dict) -> dict:
    g = lambda k: float(c.get(k, 0) or 0)  # noqa: E731
    pa, ab, h = g("PA"), g("AB"), g("H")
    b1 = g("1B") if c.get("1B") is not None else h - g("2B") - g("3B") - g("HR")
    tb = b1 + 2 * g("2B") + 3 * g("3B") + 4 * g("HR")
    obp_den = ab + g("BB") + g("HBP") + g("SF")
    avg = h / ab if ab else 0.0
    obp = (h + g("BB") + g("HBP")) / obp_den if obp_den else 0.0
    slg = tb / ab if ab else 0.0
    woba_num = (WOBA_W["BB"] * (g("BB") - g("IBB")) + WOBA_W["HBP"] * g("HBP") + WOBA_W["1B"] * b1 +
                WOBA_W["2B"] * g("2B") + WOBA_W["3B"] * g("3B") + WOBA_W["HR"] * g("HR"))
    woba_den = ab + g("BB") - g("IBB") + g("SF") + g("HBP")
    bip = ab - g("K") - g("HR") + g("SF")
    return {
        "PA": pa, "AB": ab, "H": h, "2B": g("2B"), "3B": g("3B"), "HR": g("HR"), "R": g("R"),
        "RBI": g("RBI"), "BB": g("BB"), "K": g("K"), "HBP": g("HBP"), "SB": g("SB"), "CS": g("CS"),
        "AVG": avg, "OBP": obp, "SLG": slg, "OPS": obp + slg, "ISO": slg - avg,
        "wOBA": woba_num / woba_den if woba_den else 0.0,
        "BABIP": (h - g("HR")) / bip if bip > 0 else 0.0,
        "K%": g("K") / pa if pa else 0.0, "BB%": g("BB") / pa if pa else 0.0,
    }


def pitching_line(c: dict, fip_const: float = 3.15) -> dict:
    g = lambda k: float(c.get(k, 0) or 0)  # noqa: E731
    outs, bf = g("OUTS"), g("BF")
    ip = outs / 3.0
    return {
        "G": g("G"), "GS": g("GS"), "W": g("W"), "L": g("L"), "SV": g("SV"), "HLD": g("HLD"),
        "IP": ip, "IPs": _ip_str(outs), "BF": bf, "H": g("H"), "R": g("R"), "ER": g("ER"),
        "HR": g("HR"), "BB": g("BB"), "K": g("K"), "HBP": g("HBP"),
        "ERA": 9 * g("ER") / ip if ip else 0.0,
        "RA9": 9 * g("R") / ip if ip else 0.0,
        "WHIP": (g("H") + g("BB")) / ip if ip else 0.0,
        "K/9": 9 * g("K") / ip if ip else 0.0,
        "BB/9": 9 * g("BB") / ip if ip else 0.0,
        "HR/9": 9 * g("HR") / ip if ip else 0.0,
        "K%": g("K") / bf if bf else 0.0, "BB%": g("BB") / bf if bf else 0.0,
        "FIP": (13 * g("HR") + 3 * (g("BB") + g("HBP")) - 2 * g("K")) / ip + fip_const if ip else 0.0,
        "NP": g("NP"),
    }
