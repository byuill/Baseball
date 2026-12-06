"""Team roster and depth chart."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Team:
    id: int
    abbr: str
    name: str
    league: str = ""          # AL / NL
    division: str = ""        # e.g. "AL East"
    venue_id: int = 0
    roster: list = field(default_factory=list)     # active roster player ids (~26)
    reserves: list = field(default_factory=list)   # rest of 40-man / minors (not used in games)
    # lineups: list of [player_id, position] in batting order (9 entries)
    lineup_R: list = field(default_factory=list)   # vs right-handed starting pitcher
    lineup_L: list = field(default_factory=list)   # vs left-handed starting pitcher
    rotation: list = field(default_factory=list)   # starting pitcher ids in order
    bullpen: list = field(default_factory=list)    # relievers, best first
    closer: Optional[int] = None
    setup: list = field(default_factory=list)      # high-leverage relievers
    custom_depth: bool = False                     # True if the user edited lineups/staff

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Team":
        t = cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})
        t.lineup_R = [[int(a), b] for a, b in t.lineup_R]
        t.lineup_L = [[int(a), b] for a, b in t.lineup_L]
        return t

    def lineup(self, vs_hand: str) -> list:
        return self.lineup_L if vs_hand == "L" and self.lineup_L else self.lineup_R

    def all_ids(self) -> list:
        return list(self.roster) + list(self.reserves)
