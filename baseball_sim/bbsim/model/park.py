"""Ballpark definitions and park factors."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

# Park-factor indices used by the engine (100 = neutral). Keys mirror Baseball Savant.
PF_KEYS = ("hr", "1b", "2b", "3b", "so", "bb", "bacon", "hits", "runs")


def neutral_factors() -> dict:
    return {k: 100.0 for k in PF_KEYS}


@dataclass
class Park:
    id: int
    name: str
    team: Optional[str] = None           # home team abbreviation
    city: str = ""
    # factors by batter side: {"All": {...}, "L": {...}, "R": {...}}
    factors: dict = field(default_factory=lambda: {"All": neutral_factors(), "L": neutral_factors(),
                                                   "R": neutral_factors()})
    dims: dict = field(default_factory=dict)  # leftLine, leftCenter, center, rightCenter, rightLine
    roof: str = "Open"
    turf: str = "Grass"
    elevation: Optional[float] = None
    capacity: Optional[int] = None
    custom: bool = False
    source: str = ""

    def factor(self, key: str, side: str = "All") -> float:
        """Return the factor as a multiplier (1.0 = neutral)."""
        f = self.factors.get(side) or self.factors.get("All") or {}
        v = f.get(key)
        if v is None:
            v = (self.factors.get("All") or {}).get(key, 100.0)
        return float(v) / 100.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Park":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


NEUTRAL_PARK_ID = 0


def neutral_park() -> Park:
    return Park(id=NEUTRAL_PARK_ID, name="Neutral Park", source="built-in",
                dims={"leftLine": 330, "leftCenter": 375, "center": 400, "rightCenter": 375, "rightLine": 330})
