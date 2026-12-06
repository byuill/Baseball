"""Player projections (FanGraphs Steamer / ZiPS / THE BAT / ATC / Depth Charts, or any compatible CSV).

Two ways in:

* ``load_projection_file(path)``: a CSV exported from a FanGraphs projections page (or the JSON those pages
  load, or any CSV with the same column names). This is the reliable route.
* ``fetch_fangraphs(system, kind)``: best-effort download of the JSON behind the FanGraphs projections page.
  FanGraphs has no official public API and protects the site with a Cloudflare bot challenge, so this usually
  fails for scripted clients. It never tries to get around that protection: on a challenge it raises
  :class:`FanGraphsBlocked` explaining how to export the CSV instead.

``apply_projections`` matches rows to league players by MLBAM id (FanGraphs exports include it as
``MLBAMID``), falling back to name (+ team), and stores per-player projected counts in ``player.proj``. The
simulation blends them with the stats-based estimate according to the *Talent source* assumption.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re
import unicodedata
from pathlib import Path
from typing import Callable, Optional

from .. import paths

Log = Optional[Callable[[str], None]]

FG_SYSTEMS = {
    "steamer": "Steamer", "zips": "ZiPS", "thebat": "THE BAT", "thebatx": "THE BAT X (hitters only)",
    "atc": "ATC", "fangraphsdc": "FanGraphs Depth Charts", "oopsy": "OOPSY",
    "steamerr": "Steamer (rest of season)", "rzips": "ZiPS (rest of season)",
}
FG_URL = "https://www.fangraphs.com/api/projections"

# FanGraphs team abbreviations that differ from the MLB Stats API's.
FG_TEAM = {"ARI": "AZ", "CHW": "CWS", "KCR": "KC", "SDP": "SD", "SFG": "SF", "TBR": "TB", "WSN": "WSH",
           "OAK": "ATH"}

# column aliases -> internal key
ALIASES = {
    "name": ("Name", "PlayerName", "NameASCII", "playername", "name"),
    "mlbam": ("MLBAMID", "xMLBAMID", "mlbamid", "MLBAM ID", "mlbam_id", "key_mlbam", "mlb_id"),
    "fgid": ("PlayerId", "playerid", "playerids", "IDfg", "fg_id"),
    "team": ("Team", "team", "Tm"),
    "PA": ("PA",), "AB": ("AB",), "H": ("H",), "1B": ("1B",), "2B": ("2B",), "3B": ("3B",), "HR": ("HR",),
    "BB": ("BB",), "IBB": ("IBB",), "HBP": ("HBP",), "K": ("SO", "K"), "SF": ("SF",), "SH": ("SH",),
    "SB": ("SB",), "CS": ("CS",), "GIDP": ("GDP", "GIDP"), "R": ("R",), "RBI": ("RBI",), "G": ("G",),
    "BF": ("TBF", "BF"), "IP": ("IP",), "GS": ("GS",), "SV": ("SV",), "HLD": ("HLD",), "ER": ("ER",),
    "ERA": ("ERA",), "FIP": ("FIP",), "W": ("W",), "L": ("L",), "WAR": ("WAR",), "wOBA": ("wOBA",),
}
BAT_FIELDS = ("PA", "AB", "H", "1B", "2B", "3B", "HR", "BB", "IBB", "HBP", "K", "SF", "SH", "SB", "CS", "GIDP",
              "R", "RBI", "G", "WAR", "wOBA")
PIT_FIELDS = ("BF", "IP", "G", "GS", "H", "HR", "BB", "IBB", "HBP", "K", "ER", "ERA", "FIP", "SV", "HLD", "W",
              "L", "WAR")


class FanGraphsBlocked(RuntimeError):
    """FanGraphs refused an automated request (bot challenge, 403, network policy ...)."""


class ProjectionsUnavailable(RuntimeError):
    """FanGraphs answered but had no rows for this system (e.g. not published yet for the coming season)."""


# ------------------------------------------------------------------------------------------------ parsing
def _num(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(",", "")
    if s.endswith("%"):
        s = s[:-1]
    if s in ("", "-", "null", "None", "nan", "NaN"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _pick(row: dict, key: str):
    for a in ALIASES[key]:
        if a in row and row[a] not in (None, ""):
            return row[a]
    return None


def detect_kind(columns) -> str:
    cols = set(columns)
    if cols & {"IP", "TBF", "ERA", "GS"}:
        return "pit"
    if "PA" in cols:
        return "bat"
    raise ValueError("Cannot tell whether this file holds batter or pitcher projections "
                     "(expected a PA column for batters or IP/TBF/ERA for pitchers).")


def normalize_rows(rows: list, kind: Optional[str] = None) -> tuple:
    """FanGraphs-style rows (CSV dicts or API JSON) -> (kind, [standardised dicts])."""
    if not rows:
        return kind or "bat", []
    kind = kind or detect_kind(rows[0].keys())
    fields = BAT_FIELDS if kind == "bat" else PIT_FIELDS
    out = []
    for r in rows:
        name = _pick(r, "name")
        if not name:
            continue
        name = re.sub(r"<[^>]+>", "", str(name)).strip()   # API names can be HTML links
        d = {"name": name}
        mid = _num(_pick(r, "mlbam"))
        d["mlbam"] = int(mid) if mid else None
        d["fgid"] = _pick(r, "fgid")
        pos = r.get("minpos") or r.get("Pos") or ""
        pos = str(pos).split("/")[0].strip().upper()
        if pos in ("C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "P"):
            d["pos"] = pos
        elif pos in ("OF",):
            d["pos"] = "LF"
        team = _pick(r, "team")
        team = re.sub(r"<[^>]+>", "", str(team)).strip() if team else ""
        d["team"] = FG_TEAM.get(team, team) if team and team not in ("- - -", "---", "FA") else ""
        for f in fields:
            v = _num(_pick(r, f))
            if v is not None:
                d[f] = v
        if kind == "bat":
            if "1B" not in d and "H" in d:
                d["1B"] = d["H"] - d.get("2B", 0) - d.get("3B", 0) - d.get("HR", 0)
            if not d.get("PA"):
                continue
        else:
            if "BF" not in d and "IP" in d:
                outs = d["IP"] * 3          # FanGraphs projection IP are decimal innings
                d["BF"] = outs + d.get("H", 0) + d.get("BB", 0) + d.get("HBP", 0)   # rough
            if not d.get("BF"):
                continue
        out.append(d)
    return kind, out


def load_projection_file(path) -> tuple:
    """Read a projection CSV (FanGraphs export) or JSON (FanGraphs API response). Returns (kind, rows)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if text.lstrip().startswith(("[", "{")):
        data = json.loads(text)
        if isinstance(data, dict):
            data = data.get("data") or data.get("rows") or []
        return normalize_rows(data)
    rows = list(csv.DictReader(io.StringIO(text)))
    rows = [{(k or "").strip().strip('"'): v for k, v in r.items()} for r in rows]
    return normalize_rows(rows)


# ------------------------------------------------------------------------------------------------ download
def _looks_like_challenge(resp) -> bool:
    ctype = resp.headers.get("content-type", "")
    body = resp.text[:4000] if "html" in ctype or resp.status_code != 200 else ""
    return (resp.status_code in (403, 429, 503) and ("Just a moment" in body or "cf-chl" in body
                                                    or "challenge-platform" in body or "cloudflare" in body.lower())
            or resp.headers.get("cf-mitigated") == "challenge")


BLOCKED_HELP = (
    "FanGraphs did not serve the projections to this program ({why}). FanGraphs has no public API and "
    "protects its site against automated downloads, so this is expected; bbsim does not try to get around it.\n\n"
    "Do this instead (takes a minute):\n"
    "  1. In a web browser open https://www.fangraphs.com/projections and choose the system "
    "(e.g. Steamer), 'Batters', 'All' players.\n"
    "  2. Click 'Export Data' to save a CSV. Repeat for 'Pitchers'. (Exporting may require a free "
    "FanGraphs account / membership, depending on the page.)\n"
    "  3. In bbsim: Data tab -> Projections -> 'Import projection CSV...' and pick the two files.\n"
    "See docs/FANGRAPHS.md for other options.")


def fetch_fangraphs(system: str = "steamer", kind: str = "bat", refresh: bool = False, log: Log = None,
                    timeout: float = 45.0) -> list:
    """Best-effort download of FanGraphs projections JSON. Raises FanGraphsBlocked if refused."""
    import requests
    cache = paths.ROOT / "projections" / f"fg_{system}_{kind}.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    params = {"type": system, "stats": kind, "pos": "all", "team": "0", "players": "0", "lg": "all"}
    headers = {"Accept": "application/json", "User-Agent": "bbsim/2 (personal baseball simulator)"}
    if log:
        log(f"Requesting FanGraphs {FG_SYSTEMS.get(system, system)} {kind} projections ...")
    try:
        r = requests.get(FG_URL, params=params, headers=headers, timeout=timeout)
    except requests.exceptions.ProxyError as e:
        raise FanGraphsBlocked(BLOCKED_HELP.format(
            why=f"the network policy of this computer/environment blocks fangraphs.com: {e}"))
    except requests.RequestException as e:
        raise FanGraphsBlocked(BLOCKED_HELP.format(why=f"network error: {e}"))
    if _looks_like_challenge(r):
        raise FanGraphsBlocked(BLOCKED_HELP.format(why=f"HTTP {r.status_code}, Cloudflare bot challenge"))
    if r.status_code != 200:
        raise FanGraphsBlocked(BLOCKED_HELP.format(why=f"HTTP {r.status_code}"))
    try:
        data = r.json()
    except ValueError:
        raise FanGraphsBlocked(BLOCKED_HELP.format(why="the response was not JSON"))
    if isinstance(data, dict):
        data = data.get("data") or []
    if not data:
        raise ProjectionsUnavailable(
            f"FanGraphs returned no {FG_SYSTEMS.get(system, system)} {kind} projections. The system is probably "
            f"not published yet for the coming season (ZiPS, THE BAT and ATC usually appear between December "
            f"and February; Steamer and Depth Charts are available earliest).")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data), encoding="utf-8")
    return data


# ------------------------------------------------------------------------------------------------ matching
def _norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", s.lower())
    return re.sub(r"[^a-z]", "", s)


def apply_projections(lg, rows: list, kind: str, system: str = "custom", add_missing: bool = False,
                      season: Optional[int] = None, log: Log = print, min_new: float = 50.0) -> dict:
    """Attach projected counts to league players. Returns match statistics.

    add_missing: create free agents for projected players not in the league whose projected PA/BF >= min_new.
    """
    log = log or (lambda m: None)
    by_name = {}
    for p in lg.players.values():
        by_name.setdefault(_norm_name(p.name), []).append(p)
    rm = lg.roster_map()
    matched = by_id = by_nm = 0
    unmatched = []
    for d in rows:
        p = lg.players.get(d["mlbam"]) if d.get("mlbam") else None
        if p is not None:
            by_id += 1
        else:
            cands = by_name.get(_norm_name(d["name"]), [])
            if len(cands) > 1 and d.get("team"):
                cands = [c for c in cands if rm.get(c.id) == d["team"] or c.orig_team == d["team"]] or cands
            if len(cands) == 1 and not (d.get("mlbam") and cands[0].id > 0 and cands[0].id != d["mlbam"]):
                p = cands[0]
                by_nm += 1
        if p is None:
            unmatched.append(d)
            continue
        _store(p, d, kind, system)
        matched += 1
    added = 0
    if add_missing and unmatched:
        size = "PA" if kind == "bat" else "BF"
        added = _add_missing(lg, [d for d in unmatched if d.get(size, 0) >= min_new], kind, system, season, log)
    lg.meta.setdefault("projections", {})[kind] = {
        "system": system, "rows": len(rows), "matched": matched, "added": added,
        "imported": dt.date.today().isoformat()}
    log(f"Projections ({kind}, {system}): {len(rows)} rows, {matched} matched ({by_id} by MLBAM id, "
        f"{by_nm} by name), {added} added as free agents, {len(unmatched) - added} not in league.")
    return {"rows": len(rows), "matched": matched, "by_id": by_id, "by_name": by_nm, "added": added,
            "unmatched": [u["name"] for u in unmatched]}


def _store(p, d: dict, kind: str, system: str):
    fields = BAT_FIELDS if kind == "bat" else PIT_FIELDS
    proj = dict(p.proj or {})
    proj[kind] = {f: round(d[f], 3) for f in fields if f in d}
    proj["system"] = system
    if d.get("team"):
        proj["team"] = d["team"]
    p.proj = proj


def _add_missing(lg, unmatched: list, kind: str, system: str, season: Optional[int], log) -> int:
    """Create free-agent players for projected players who are not in the league (prospects etc.)."""
    from ..model.player import Player
    ids = [d["mlbam"] for d in unmatched if d.get("mlbam")]
    bios = {}
    if ids:
        try:
            from .sources import people
            for b in people(ids, season or lg.season):
                bios[b["id"]] = b
        except Exception as e:  # offline: fall back to the projection's own fields
            log(f"  could not fetch bios for new players ({e}); using defaults")
    n = 0
    for d in unmatched:
        pid = d.get("mlbam")
        if not pid or pid in lg.players:
            continue
        b = bios.get(pid, {})
        pos = (b.get("primaryPosition") or {}).get("abbreviation") or d.get("pos") or ("P" if kind == "pit" else "DH")
        if pos == "OF":
            pos = "LF"
        p = Player(id=pid, name=b.get("fullName") or d["name"], pos=pos,
                   bats=(b.get("batSide") or {}).get("code", "R"), throws=(b.get("pitchHand") or {}).get("code", "R"),
                   age=b.get("currentAge"), notes=f"added from {system} projections")
        _store(p, d, kind, system)
        lg.players[pid] = p
        n += 1
    return n


def clear_projections(lg):
    for p in lg.players.values():
        p.proj = {}
    lg.meta.pop("projections", None)


# ------------------------------------------------------------------------------------------------ helpers
def projected_rates_bat(proj: dict) -> Optional[dict]:
    b = (proj or {}).get("bat")
    if not b or b.get("PA", 0) < 1:
        return None
    pa = b["PA"]
    ab = b.get("AB", pa - b.get("BB", 0) - b.get("HBP", 0) - b.get("SF", 0) - b.get("SH", 0))
    hr = b.get("HR", 0)
    nh = max(b.get("H", 0) - hr, 0.0)
    bip = ab - b.get("K", 0) - hr + b.get("SF", 0)
    opp = b.get("1B", nh) + b.get("BB", 0) + b.get("HBP", 0)
    att = b.get("SB", 0) + b.get("CS", 0)
    return {"PA": pa, "K": b.get("K", 0) / pa, "BB": b.get("BB", 0) / pa,
            "HBP": b["HBP"] / pa if "HBP" in b else None, "HR": hr / pa,
            "BABIP": nh / bip if bip > 0 else None, "X2B": b.get("2B", 0) / nh if nh > 0 else None,
            "X3B": b.get("3B", 0) / nh if nh > 0 else None, "SB_ATT": att / opp if opp > 0 else None,
            "SB_SUCC": b.get("SB", 0) / att if att > 0 else None}


def projected_rates_pit(proj: dict) -> Optional[dict]:
    q = (proj or {}).get("pit")
    if not q or q.get("BF", 0) < 1:
        return None
    bf = q["BF"]
    hr = q.get("HR", 0)
    bip = bf - q.get("K", 0) - q.get("BB", 0) - q.get("HBP", 0.009 * bf) - hr - 0.004 * bf
    return {"BF": bf, "K": q.get("K", 0) / bf, "BB": q.get("BB", 0) / bf,
            "HBP": q["HBP"] / bf if "HBP" in q else None, "HR": hr / bf,
            "BABIP": (q.get("H", 0) - hr) / bip if bip > 0 and "H" in q else None,
            "G": q.get("G"), "GS": q.get("GS"), "IP": q.get("IP")}
