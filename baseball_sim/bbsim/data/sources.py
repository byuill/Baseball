"""Download raw data from the MLB Stats API and Baseball Savant into a cache folder.

Every file is cached under ``<BBSIM_HOME>/raw/<season>/`` so the build step can
run offline and repeatedly. Nothing here interprets the data; see build.py.
"""
from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Callable, Optional

from .http import cached_json, cached_text, DownloadError
from .. import paths

MLB = "https://statsapi.mlb.com/api/v1"
SAVANT = "https://baseballsavant.mlb.com"

SAVANT_SELECTIONS = ("pa,k_percent,bb_percent,pull_percent,straightaway_percent,opposite_percent,"
                     "groundballs_percent,flyballs_percent,linedrives_percent,popups_percent,"
                     "hard_hit_percent,barrel_batted_rate,sweet_spot_percent,exit_velocity_avg,"
                     "sprint_speed,babip,xba,xwoba")

OAA_POS = {"1B": 3, "2B": 4, "3B": 5, "SS": 6, "LF": 7, "CF": 8, "RF": 9}

Log = Optional[Callable[[str], None]]


def _log(log: Log, msg: str):
    if log:
        log(msg)


# ----------------------------------------------------------------------------- MLB Stats API
def teams(season: int, refresh=False, log: Log = None) -> list:
    d = cached_json(f"{MLB}/teams", paths.raw_dir(season) / "teams.json",
                    {"sportId": 1, "season": season, "hydrate": "division,league"}, refresh, log)
    return d.get("teams", [])


def roster(team_id: int, season: int, roster_type: str = "40Man", current: bool = True,
           refresh=False, log: Log = None) -> list:
    params = {"rosterType": roster_type}
    tag = "current"
    if not current:
        params["season"] = season
        tag = str(season)
    d = cached_json(f"{MLB}/teams/{team_id}/roster",
                    paths.raw_dir(season) / "rosters" / f"{team_id}_{roster_type}_{tag}.json",
                    params, refresh, log)
    return d.get("roster", [])


def players(season: int, refresh=False, log: Log = None) -> list:
    d = cached_json(f"{MLB}/sports/1/players", paths.raw_dir(season) / "players.json",
                    {"season": season}, refresh, log)
    return d.get("people", [])


def people(ids: list, season: int, refresh=False, log: Log = None) -> list:
    """Bio data for arbitrary player ids (batched, cached per batch)."""
    out = []
    ids = sorted(set(int(i) for i in ids))
    for i in range(0, len(ids), 150):
        chunk = ids[i:i + 150]
        key = f"people_{chunk[0]}_{chunk[-1]}_{len(chunk)}.json"
        d = cached_json(f"{MLB}/people", paths.raw_dir(season) / "people" / key,
                        {"personIds": ",".join(map(str, chunk))}, refresh, log)
        out.extend(d.get("people", []))
    return out


def season_stats(group: str, season: int, refresh=False, log: Log = None) -> list:
    d = cached_json(f"{MLB}/stats", paths.raw_dir(season) / f"stats_{group}.json",
                    {"stats": "season", "group": group, "season": season, "sportIds": 1,
                     "playerPool": "all", "limit": 6000}, refresh, log)
    return d["stats"][0]["splits"] if d.get("stats") else []


def split_stats(group: str, season: int, refresh=False, log: Log = None) -> list:
    d = cached_json(f"{MLB}/stats", paths.raw_dir(season) / f"splits_{group}.json",
                    {"stats": "statSplits", "group": group, "season": season, "sitCodes": "vl,vr",
                     "sportIds": 1, "playerPool": "all", "limit": 8000}, refresh, log)
    return d["stats"][0]["splits"] if d.get("stats") else []


def venues(venue_ids: list, season: int, refresh=False, log: Log = None) -> list:
    d = cached_json(f"{MLB}/venues", paths.raw_dir(season) / "venues.json",
                    {"venueIds": ",".join(map(str, sorted(set(venue_ids)))),
                     "hydrate": "fieldInfo,location"}, refresh, log)
    return d.get("venues", [])


def schedule(season: int, refresh=False, log: Log = None) -> list:
    d = cached_json(f"{MLB}/schedule", paths.raw_dir(season) / "schedule.json",
                    {"sportId": 1, "season": season, "gameType": "R"}, refresh, log)
    games = []
    for day in d.get("dates", []):
        for g in day.get("games", []):
            games.append(g)
    return games


# ----------------------------------------------------------------------------- Baseball Savant
def _csv_rows(text: str) -> list:
    text = text.lstrip("﻿")
    if not text.strip() or text.lstrip().startswith("<"):
        return []
    return list(csv.DictReader(io.StringIO(text)))


def savant_custom(kind: str, season: int, refresh=False, log: Log = None) -> list:
    """kind = 'batter' or 'pitcher'."""
    text = cached_text(f"{SAVANT}/leaderboard/custom", paths.raw_dir(season) / f"savant_{kind}.csv",
                       {"year": season, "type": kind, "filter": "", "min": 1,
                        "selections": SAVANT_SELECTIONS, "chart": "false", "csv": "true"}, refresh, log)
    return _csv_rows(text)


def savant_sprint(season: int, refresh=False, log: Log = None) -> list:
    text = cached_text(f"{SAVANT}/leaderboard/sprint_speed", paths.raw_dir(season) / "sprint_speed.csv",
                       {"year": season, "position": "", "team": "", "min": 0, "csv": "true"}, refresh, log)
    return _csv_rows(text)


def savant_oaa(season: int, refresh=False, log: Log = None) -> dict:
    """Outs above average by position: {pos: [rows]}."""
    out = {}
    for pos, code in OAA_POS.items():
        text = cached_text(f"{SAVANT}/leaderboard/outs_above_average",
                           paths.raw_dir(season) / f"oaa_{pos}.csv",
                           {"type": "Fielder", "startYear": season, "endYear": season, "split": "no",
                            "team": "", "range": "year", "min": 1, "pos": code, "roles": "",
                            "viz": "hide", "csv": "true"}, refresh, log)
        out[pos] = _csv_rows(text)
    return out


def savant_arm(season: int, refresh=False, log: Log = None) -> list:
    text = cached_text(f"{SAVANT}/leaderboard/arm-strength", paths.raw_dir(season) / "arm_strength.csv",
                       {"type": "player", "year": season, "minThrows": 1, "pos": "", "team": "",
                        "csv": "true"}, refresh, log)
    return _csv_rows(text)


def savant_poptime(season: int, refresh=False, log: Log = None) -> list:
    text = cached_text(f"{SAVANT}/leaderboard/poptime", paths.raw_dir(season) / "poptime.csv",
                       {"year": season, "team": "", "min2b": 1, "min3b": 0, "csv": "true"}, refresh, log)
    return _csv_rows(text)


def savant_park_factors(season: int, bat_side: str = "", rolling: int = 3, refresh=False,
                        log: Log = None) -> list:
    """Statcast park factors (indices, 100 = neutral). bat_side '', 'L' or 'R'."""
    side = bat_side or "All"
    text = cached_text(f"{SAVANT}/leaderboard/statcast-park-factors",
                       paths.raw_dir(season) / f"parkfactors_{side}_{rolling}.html",
                       {"type": "year", "year": season, "batSide": bat_side, "stat": "index_wOBA",
                        "condition": "All", "rolling": rolling}, refresh, log)
    m = re.search(r"var data = (\[.*?\]);", text, re.S)
    if not m:
        return []
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return []


# ----------------------------------------------------------------------------- orchestration
STEPS = ("teams", "rosters", "bios", "batting", "pitching", "fielding", "splits", "statcast",
         "sprint", "defense", "parks", "venues", "schedule", "minors")


def download_all(season: int, stats_seasons: list, schedule_season: Optional[int] = None,
                 current_rosters: bool = True, refresh: bool = False, steps=STEPS,
                 log: Log = print, progress: Optional[Callable[[int, int], None]] = None,
                 cancelled: Optional[Callable[[], bool]] = None) -> dict:
    """Download everything needed to build a league.

    season          roster season (teams, venues, park factors)
    stats_seasons   seasons whose player stats are downloaded (e.g. [2026, 2025, 2024])
    schedule_season season whose regular-season schedule is used for season sims
    """
    errors = []
    tasks = []
    tasks.append(("teams", lambda: teams(season, refresh, log)))
    for s in stats_seasons:
        if "bios" in steps:
            tasks.append((f"bios {s}", lambda s=s: players(s, refresh, log)))
        if "batting" in steps:
            tasks.append((f"batting {s}", lambda s=s: season_stats("hitting", s, refresh, log)))
        if "pitching" in steps:
            tasks.append((f"pitching {s}", lambda s=s: season_stats("pitching", s, refresh, log)))
        if "fielding" in steps:
            tasks.append((f"fielding {s}", lambda s=s: season_stats("fielding", s, refresh, log)))
        if "splits" in steps:
            tasks.append((f"batting splits {s}", lambda s=s: split_stats("hitting", s, refresh, log)))
            tasks.append((f"pitching splits {s}", lambda s=s: split_stats("pitching", s, refresh, log)))
        if "statcast" in steps:
            tasks.append((f"statcast batters {s}", lambda s=s: savant_custom("batter", s, refresh, log)))
            tasks.append((f"statcast pitchers {s}", lambda s=s: savant_custom("pitcher", s, refresh, log)))
        if "sprint" in steps:
            tasks.append((f"sprint speed {s}", lambda s=s: savant_sprint(s, refresh, log)))
        if "minors" in steps:
            from .minors import LEVELS, minor_stats
            for sid, lev in LEVELS.items():
                for grp in ("hitting", "pitching"):
                    tasks.append((f"minor leagues {lev} {grp} {s}",
                                  lambda s=s, sid=sid, grp=grp: minor_stats(grp, s, sid, refresh, log)))
        if "defense" in steps:
            tasks.append((f"outs above average {s}", lambda s=s: savant_oaa(s, refresh, log)))
            tasks.append((f"arm strength {s}", lambda s=s: savant_arm(s, refresh, log)))
            tasks.append((f"catcher pop time {s}", lambda s=s: savant_poptime(s, refresh, log)))
    if "parks" in steps:
        pf_season = max(stats_seasons) if stats_seasons else season
        for side in ("", "L", "R"):
            for rolling in (3, 1):
                tasks.append((f"park factors {side or 'All'} ({rolling}yr)",
                              lambda side=side, rolling=rolling: savant_park_factors(pf_season, side, rolling,
                                                                                     refresh, log)))
    if "schedule" in steps and schedule_season:
        tasks.append((f"schedule {schedule_season}", lambda: schedule(schedule_season, refresh, log)))

    total = len(tasks) + (1 if "rosters" in steps else 0) + (1 if "venues" in steps else 0)
    done = 0

    def tick():
        nonlocal done
        done += 1
        if progress:
            progress(done, total)

    team_list = []
    for name, fn in tasks:
        if cancelled and cancelled():
            raise RuntimeError("cancelled")
        _log(log, f"Downloading {name} ...")
        try:
            res = fn()
            if name == "teams":
                team_list = res
            n = len(res) if hasattr(res, "__len__") else "?"
            _log(log, f"   ok ({n} records)")
        except DownloadError as e:
            errors.append(str(e))
            _log(log, f"   FAILED: {e}")
        tick()

    if "rosters" in steps and team_list:
        _log(log, f"Downloading {'current' if current_rosters else season} 40-man/active rosters for "
                  f"{len(team_list)} teams ...")
        for t in team_list:
            if cancelled and cancelled():
                raise RuntimeError("cancelled")
            for rt in ("40Man", "active"):
                try:
                    roster(t["id"], season, rt, current_rosters, refresh, log)
                except DownloadError as e:
                    errors.append(str(e))
                    _log(log, f"   FAILED {t.get('abbreviation')}: {e}")
        _log(log, "   ok")
        tick()
    if "venues" in steps and team_list:
        _log(log, "Downloading venue dimensions ...")
        try:
            venues([t["venue"]["id"] for t in team_list if t.get("venue")], season, refresh, log)
            _log(log, "   ok")
        except DownloadError as e:
            errors.append(str(e))
            _log(log, f"   FAILED: {e}")
        tick()
    _log(log, f"Download finished with {len(errors)} error(s).")
    return {"errors": errors}


def raw_available(season: int) -> dict:
    """Which raw files exist for a season (for the GUI status panel)."""
    d: Path = paths.raw_dir(season)
    files = {
        "teams": "teams.json", "bios": "players.json", "batting": "stats_hitting.json",
        "pitching": "stats_pitching.json", "fielding": "stats_fielding.json",
        "batting splits": "splits_hitting.json", "pitching splits": "splits_pitching.json",
        "statcast batters": "savant_batter.csv", "statcast pitchers": "savant_pitcher.csv",
        "sprint speed": "sprint_speed.csv", "OAA (SS)": "oaa_SS.csv", "arm strength": "arm_strength.csv",
        "pop time": "poptime.csv", "park factors": "parkfactors_All_3.html", "venues": "venues.json",
        "schedule": "schedule.json",
    }
    out = {k: (d / v).exists() for k, v in files.items()}
    out["rosters"] = (d / "rosters").exists() and any((d / "rosters").iterdir())
    out["minor leagues"] = all((d / f"milb_{g}_{sid}.json").exists() for sid in (11, 12, 13, 14)
                               for g in ("hitting", "pitching"))
    return out
