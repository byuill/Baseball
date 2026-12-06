"""League container: players, teams, parks, schedule, league averages.

A League is fully self-contained and is saved/loaded as a (optionally gzipped)
JSON file, so user-modified rosters (trades, synthetic players) can be stored
and shared.
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Optional

from .constants import DEFAULT_LEAGUE
from .park import Park, neutral_park, NEUTRAL_PARK_ID
from .player import Player
from .team import Team


class League:
    def __init__(self, season: int = 0, name: str = ""):
        self.season = season
        self.name = name or f"MLB {season}"
        self.players: dict[int, Player] = {}
        self.teams: dict[str, Team] = {}
        self.parks: dict[int, Park] = {NEUTRAL_PARK_ID: neutral_park()}
        self.schedule: list[dict] = []        # {"date","away","home","park"}
        self.lg: dict = json.loads(json.dumps(DEFAULT_LEAGUE))  # league averages / reference rates
        self.meta: dict = {"created": time.strftime("%Y-%m-%d %H:%M:%S")}

    # ------------------------------------------------------------------ queries
    def team_of(self, pid: int) -> Optional[str]:
        for abbr, t in self.teams.items():
            if pid in t.roster or pid in t.reserves:
                return abbr
        return None

    def roster_map(self) -> dict:
        m = {}
        for abbr, t in self.teams.items():
            for pid in t.roster:
                m[pid] = abbr
            for pid in t.reserves:
                m.setdefault(pid, abbr)
        return m

    def free_agents(self) -> list:
        rostered = self.roster_map()
        return [pid for pid in self.players if pid not in rostered]

    def home_park(self, abbr: str) -> Park:
        t = self.teams.get(abbr)
        if t and t.venue_id in self.parks:
            return self.parks[t.venue_id]
        return self.parks[NEUTRAL_PARK_ID]

    def next_synthetic_id(self) -> int:
        neg = [pid for pid in self.players if pid < 0]
        return (min(neg) - 1) if neg else -1

    def find(self, text: str) -> list:
        text = text.lower()
        return [p for p in self.players.values() if text in p.name.lower()]

    # ------------------------------------------------------------- mutations
    def add_player(self, p: Player, team: Optional[str] = None, active: bool = True):
        self.players[p.id] = p
        if team:
            self.move_player(p.id, team, active=active)

    def remove_from_teams(self, pid: int):
        for t in self.teams.values():
            for lst in (t.roster, t.reserves, t.rotation, t.bullpen, t.setup):
                while pid in lst:
                    lst.remove(pid)
            if t.closer == pid:
                t.closer = None
            t.lineup_R = [e for e in t.lineup_R if e[0] != pid]
            t.lineup_L = [e for e in t.lineup_L if e[0] != pid]

    def move_player(self, pid: int, team: Optional[str], active: bool = True):
        """Move a player to `team` (None = release to free agency)."""
        self.remove_from_teams(pid)
        if team:
            t = self.teams[team]
            (t.roster if active else t.reserves).append(pid)

    def trade(self, team_a: str, ids_a: list, team_b: str, ids_b: list):
        """Swap players: ids_a go from team_a to team_b, ids_b from team_b to team_a."""
        for pid in ids_a:
            active = pid in self.teams[team_a].roster
            self.move_player(pid, team_b, active)
        for pid in ids_b:
            active = pid in self.teams[team_b].roster
            self.move_player(pid, team_a, active)

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {
            "format": "bbsim-league-1",
            "season": self.season,
            "name": self.name,
            "meta": self.meta,
            "lg": self.lg,
            "parks": [p.to_dict() for p in self.parks.values()],
            "teams": [t.to_dict() for t in self.teams.values()],
            "players": [p.to_dict() for p in self.players.values()],
            "schedule": self.schedule,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "League":
        lg = cls(d.get("season", 0), d.get("name", ""))
        lg.meta = d.get("meta", {})
        lg.lg.update(d.get("lg", {}))
        for pd_ in d.get("parks", []):
            p = Park.from_dict(pd_)
            lg.parks[p.id] = p
        lg.parks.setdefault(NEUTRAL_PARK_ID, neutral_park())
        for td in d.get("teams", []):
            t = Team.from_dict(td)
            lg.teams[t.abbr] = t
        for pd_ in d.get("players", []):
            p = Player.from_dict(pd_)
            lg.players[p.id] = p
        lg.schedule = d.get("schedule", [])
        return lg

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.meta["saved"] = time.strftime("%Y-%m-%d %H:%M:%S")
        data = json.dumps(self.to_dict(), separators=(",", ":"))
        if path.suffix == ".gz":
            with gzip.open(path, "wt", encoding="utf-8") as f:
                f.write(data)
        else:
            path.write_text(data, encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> "League":
        path = Path(path)
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as f:
                d = json.load(f)
        else:
            d = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(d)
