"""Aggregate simulation output into tables, text box scores and files."""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

import pandas as pd

from ..model.constants import WOBA_W
from ..model.player import batting_line


def _name(lg, pid):
    p = lg.players.get(pid)
    return p.name if p else str(pid)


# --------------------------------------------------------------------------- player tables
def batting_table(reps: list, lg, real: bool = True) -> pd.DataFrame:
    n = max(len(reps), 1)
    tot, team = defaultdict(lambda: defaultdict(float)), {}
    games = defaultdict(int)
    for r in reps:
        for pid, line in r["bat"].items():
            t = tot[pid]
            for k, v in line.items():
                t[k] += v
        team.update(r["team_of"])
        if r.get("lines"):
            pass
    rows = []
    for pid, c in tot.items():
        if c["PA"] <= 0:
            continue
        ab = c["AB"]
        obp_den = ab + c["BB"] + c["HBP"] + c["SF"]
        tb = c["1B"] + 2 * c["2B"] + 3 * c["3B"] + 4 * c["HR"]
        woba_den = ab + c["BB"] + c["SF"] + c["HBP"]
        woba = (WOBA_W["BB"] * c["BB"] + WOBA_W["HBP"] * c["HBP"] + WOBA_W["1B"] * c["1B"] + WOBA_W["2B"] * c["2B"]
                + WOBA_W["3B"] * c["3B"] + WOBA_W["HR"] * c["HR"]) / woba_den if woba_den else 0
        p = lg.players.get(pid)
        row = {"pid": pid, "Name": _name(lg, pid), "Team": team.get(pid, ""), "Pos": p.pos if p else ""}
        for k in ("PA", "AB", "R", "H", "2B", "3B", "HR", "RBI", "BB", "K", "HBP", "SB", "CS", "SF", "GIDP", "ROE"):
            row[k] = round(c[k] / n, 1)
        row.update({"AVG": c["H"] / ab if ab else 0, "OBP": (c["H"] + c["BB"] + c["HBP"]) / obp_den if obp_den else 0,
                    "SLG": tb / ab if ab else 0})
        row["OPS"] = row["OBP"] + row["SLG"]
        row["wOBA"] = woba
        row["K%"] = c["K"] / c["PA"]
        row["BB%"] = c["BB"] / c["PA"]
        bip = ab - c["K"] - c["HR"] + c["SF"]
        row["BABIP"] = (c["H"] - c["HR"]) / bip if bip else 0
        if real and p and p.batting.get("all", {}).get("PA"):
            rl = batting_line(p.batting["all"])
            row["real AVG"], row["real OBP"], row["real SLG"] = rl["AVG"], rl["OBP"], rl["SLG"]
            row["real HR/600"] = rl["HR"] / rl["PA"] * 600 if rl["PA"] else 0
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("PA", ascending=False).reset_index(drop=True)
    return df


def pitching_table(reps: list, lg, real: bool = True) -> pd.DataFrame:
    n = max(len(reps), 1)
    tot, team = defaultdict(lambda: defaultdict(float)), {}
    for r in reps:
        for pid, line in r["pit"].items():
            t = tot[pid]
            for k, v in line.items():
                t[k] += v
        team.update(r["team_of"])
    fip_c = lg.lg.get("fip_const", 3.15)
    rows = []
    for pid, c in tot.items():
        if c["BF"] <= 0:
            continue
        ip = c["OUTS"] / 3
        p = lg.players.get(pid)
        row = {"pid": pid, "Name": _name(lg, pid), "Team": team.get(pid, ""), "Throws": p.throws if p else ""}
        for k in ("G", "GS", "W", "L", "SV", "HLD", "BS", "BF", "H", "R", "ER", "HR", "BB", "K", "HBP", "NP"):
            row[k] = round(c[k] / n, 1)
        row["IP"] = round(ip / n, 1)
        row["ERA"] = 9 * c["ER"] / ip if ip else 0
        row["RA9"] = 9 * c["R"] / ip if ip else 0
        row["WHIP"] = (c["H"] + c["BB"]) / ip if ip else 0
        row["K/9"] = 9 * c["K"] / ip if ip else 0
        row["BB/9"] = 9 * c["BB"] / ip if ip else 0
        row["FIP"] = (13 * c["HR"] + 3 * (c["BB"] + c["HBP"]) - 2 * c["K"]) / ip + fip_c if ip else 0
        row["K%"] = c["K"] / c["BF"]
        row["BB%"] = c["BB"] / c["BF"]
        if real and p and p.pitching.get("all", {}).get("OUTS"):
            pc = p.pitching["all"]
            rip = pc["OUTS"] / 3
            row["real ERA"] = 9 * pc.get("ER", 0) / rip
            row["real K%"] = pc.get("K", 0) / max(pc.get("BF", 1), 1)
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("IP", ascending=False).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- team tables
def team_table(reps: list, lg) -> pd.DataFrame:
    per = defaultdict(lambda: defaultdict(list))
    for r in reps:
        for abbr, st in r["standings"].items():
            g = st["W"] + st["L"] + st["T"]
            if g == 0:
                continue
            d = per[abbr]
            for k in ("W", "L", "T", "RS", "RA"):
                d[k].append(st[k])
            f = r.get("flags", {}).get(abbr, {})
            for k in ("playoff", "div", "bye", "best"):
                d[k].append(f.get(k, 0))
    rows = []
    for abbr, d in per.items():
        t = lg.teams.get(abbr)
        W, L = d["W"], d["L"]
        rs, ra = statistics.mean(d["RS"]), statistics.mean(d["RA"])
        g = statistics.mean([w + l + tt for w, l, tt in zip(W, L, d["T"])])
        row = {"Team": abbr, "Name": t.name if t else abbr, "Lg": t.league if t else "", "Div": t.division if t else "",
               "W": statistics.mean(W), "L": statistics.mean(L), "W sd": statistics.pstdev(W) if len(W) > 1 else 0,
               "W min": min(W), "W max": max(W), "Win%": statistics.mean(W) / g if g else 0,
               "RS": rs, "RA": ra, "RD": rs - ra,
               "Pyth%": rs ** 1.83 / (rs ** 1.83 + ra ** 1.83) if rs + ra else 0}
        if d["playoff"] and any(r.get("flags") for r in reps):
            row.update({"Playoff%": float(statistics.mean(d["playoff"])), "Division%": float(statistics.mean(d["div"])),
                        "Bye%": float(statistics.mean(d["bye"])), "Best record%": float(statistics.mean(d["best"]))})
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("W", ascending=False).reset_index(drop=True)
    return df


def games_table(reps: list, lg) -> pd.DataFrame:
    rows = []
    for r in reps:
        for g in r["games"]:
            row = dict(g)
            for k in ("wp", "lp", "sv", "away_sp", "home_sp"):
                row[k] = _name(lg, g[k]) if g.get(k) else ""
            row["park"] = lg.parks[g["park"]].name if g.get("park") in lg.parks else g.get("park")
            rows.append(row)
    return pd.DataFrame(rows)


def suite_table(reps: list, lg) -> pd.DataFrame:
    acc = defaultdict(lambda: {"G": 0, "away_W": 0, "home_W": 0, "T": 0, "away_R": 0, "home_R": 0,
                               "margins": [], "away": "", "home": "", "label": ""})
    for r in reps:
        for g in r["games"]:
            k = g.get("item", 1)
            a = acc[k]
            a["away"], a["home"], a["label"] = g["away"], g["home"], g.get("label", "")
            a["G"] += 1
            a["away_R"] += g["away_runs"]
            a["home_R"] += g["home_runs"]
            a["margins"].append(g["home_runs"] - g["away_runs"])
            if g["tie"]:
                a["T"] += 1
            elif g["winner"] == g["home"]:
                a["home_W"] += 1
            else:
                a["away_W"] += 1
    rows = []
    for k in sorted(acc):
        a = acc[k]
        G = a["G"]
        rows.append({"#": k, "Matchup": a["label"], "Away": a["away"], "Home": a["home"], "Games": G,
                     "Away W": a["away_W"], "Home W": a["home_W"], "Away Win%": a["away_W"] / G if G else 0,
                     "Home Win%": a["home_W"] / G if G else 0, "Away R/G": a["away_R"] / G if G else 0,
                     "Home R/G": a["home_R"] / G if G else 0,
                     "Total R/G": (a["away_R"] + a["home_R"]) / G if G else 0,
                     "Margin sd": statistics.pstdev(a["margins"]) if G > 1 else 0})
    return pd.DataFrame(rows)


def league_summary(reps: list, lg) -> dict:
    tot = defaultdict(float)
    games = 0
    for r in reps:
        games += len(r["games"])
        for line in r["bat"].values():
            for k, v in line.items():
                tot[k] += v
    pa = tot["PA"] or 1
    ab = tot["AB"] or 1
    bip = tot["AB"] - tot["K"] - tot["HR"] + tot["SF"]
    real = lg.lg
    return {
        "games": games, "runs/team-game": tot["R"] / max(games * 2, 1),
        "AVG": tot["H"] / ab, "OBP": (tot["H"] + tot["BB"] + tot["HBP"]) / max(tot["AB"] + tot["BB"] + tot["HBP"] + tot["SF"], 1),
        "SLG": (tot["1B"] + 2 * tot["2B"] + 3 * tot["3B"] + 4 * tot["HR"]) / ab,
        "K%": tot["K"] / pa, "BB%": tot["BB"] / pa, "HR%": tot["HR"] / pa,
        "BABIP": (tot["H"] - tot["HR"]) / bip if bip else 0,
        "real K%": real["pa"]["K"], "real BB%": real["pa"]["BB"], "real HR%": real["pa"]["HR"],
        "real BABIP": real["babip"], "real R/team-game (RA9)": real.get("ra9"),
    }


# --------------------------------------------------------------------------- box score
def format_box(res: dict, lg) -> str:
    out = []
    a, h = res["away"], res["home"]
    la, lh = res["line"]["away"], res["line"]["home"]
    n = len(la)
    head = "      " + " ".join(f"{i + 1:>2}" for i in range(n)) + "    R  H  E"
    out.append(head)

    def ls(abbr, line, runs, hits, err):
        cells = " ".join(" x" if v is None else f"{v:>2}" for v in line)
        return f"{abbr:<5} {cells}   {runs:>2} {hits:>2} {err:>2}"
    out.append(ls(a, la, res["away_runs"], res["away_hits"], res["away_err"]))
    out.append(ls(h, lh, res["home_runs"], res["home_hits"], res["home_err"]))
    park = lg.parks.get(res.get("park"))
    out.append(f"\n{park.name if park else ''}  {res.get('date', '')}")
    if res.get("wp"):
        dec = f"W: {_name(lg, res['wp'])}   L: {_name(lg, res['lp'])}"
        if res.get("sv"):
            dec += f"   SV: {_name(lg, res['sv'])}"
        out.append(dec)
    elif res.get("tie"):
        out.append("Tie (max innings)")
    for side in ("away", "home"):
        abbr = res[side]
        out.append(f"\n{abbr} batting{'':<17} AB  R  H 2B 3B HR RBI BB  K SB")
        pos = {pid: p for pid, p in res["lineups"][side]}
        for pid, l in res["bat"][side].items():
            nm = f"{_name(lg, pid)} {pos.get(pid, '')}"
            out.append(f"  {nm:<28}{l['AB']:>3}{l['R']:>3}{l['H']:>3}{l['2B']:>3}{l['3B']:>3}{l['HR']:>3}"
                       f"{l['RBI']:>4}{l['BB']:>3}{l['K']:>3}{l['SB']:>3}")
        out.append(f"\n{abbr} pitching{'':<16}  IP  H  R ER BB  K HR  NP")
        for pid, l in res["pit"][side].items():
            dec = "".join(f" ({k})" for k in ("W", "L", "SV", "HLD", "BS") if l.get(k))
            nm = _name(lg, pid) + dec
            ip = f"{l['OUTS'] // 3}.{l['OUTS'] % 3}"
            out.append(f"  {nm:<28}{ip:>4}{l['H']:>3}{l['R']:>3}{l['ER']:>3}{l['BB']:>3}{l['K']:>3}{l['HR']:>3}{l['NP']:>4}")
    return "\n".join(out)


# --------------------------------------------------------------------------- saving
def save_outputs(out_dir, reps: list, lg, settings, config: dict) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(settings.to_dict(), indent=2))
    (out / "run_config.json").write_text(json.dumps({**config, "league": lg.name, "league_meta": lg.meta,
                                                     "seeds": [r.get("seed") for r in reps]}, indent=2, default=str))
    games_table(reps, lg).to_csv(out / "games.csv", index=False)
    batting_table(reps, lg).to_csv(out / "batting_summary.csv", index=False)
    pitching_table(reps, lg).to_csv(out / "pitching_summary.csv", index=False)
    tt = team_table(reps, lg)
    tt.to_csv(out / "team_summary.csv", index=False)
    rows = []
    for r in reps:
        for abbr, st in r["standings"].items():
            rows.append({"rep": r["rep"], "team": abbr, **st, **r.get("flags", {}).get(abbr, {})})
    pd.DataFrame(rows).to_csv(out / "standings_by_replicate.csv", index=False)
    if reps and reps[0].get("mode") == "suite":
        suite_table(reps, lg).to_csv(out / "suite_summary.csv", index=False)
    if any(r.get("lines") for r in reps):
        bl = [dict(x, Name=_name(lg, x["pid"])) for r in reps if r.get("lines") for x in r["lines"]["bat"]]
        pl = [dict(x, Name=_name(lg, x["pid"])) for r in reps if r.get("lines") for x in r["lines"]["pit"]]
        pd.DataFrame(bl).to_csv(out / "batting_game_logs.csv", index=False)
        pd.DataFrame(pl).to_csv(out / "pitching_game_logs.csv", index=False)
    pbps = [(gid, a, h, lines) for r in reps for gid, a, h, lines in r.get("pbp", [])]
    if pbps:
        with open(out / "play_by_play.txt", "w") as f:
            for gid, a, h, lines in pbps:
                f.write(f"===== {gid}: {a} @ {h}\n" + "\n".join(lines) + "\n\n")
    bbs = [b for r in reps for b in r.get("batted_balls", [])]
    if bbs:
        df = pd.DataFrame(bbs, columns=["game", "inning", "batter", "pitcher", "type", "dir", "angle", "hard", "fielder",
                                        "result"])
        df["batter_name"] = df["batter"].map(lambda p: _name(lg, p))
        df.to_csv(out / "batted_balls.csv", index=False)
    summ = league_summary(reps, lg)
    (out / "league_summary.json").write_text(json.dumps(summ, indent=2))
    with open(out / "summary.txt", "w") as f:
        f.write(f"bbsim run: {config.get('mode')}  replicates={len(reps)}\nLeague: {lg.name}\n\n")
        f.write("League environment (sim vs real):\n")
        for k, v in summ.items():
            f.write(f"  {k:<26}{v:.4f}\n" if isinstance(v, float) else f"  {k:<26}{v}\n")
        if not tt.empty:
            f.write("\nTeams:\n" + tt.to_string(index=False, float_format=lambda x: f"{x:.3f}") + "\n")
    return out
