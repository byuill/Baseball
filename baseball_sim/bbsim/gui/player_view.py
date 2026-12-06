"""Player detail dialog and player-table builders."""
from __future__ import annotations

import pandas as pd
from PySide6.QtWidgets import QDialog, QLabel, QTabWidget, QVBoxLayout

from ..model.depth import batter_value, pitcher_value
from ..model.player import batting_line, pitching_line
from .common import AppState, DataTable
from .plots import Canvas, draw_profile


def player_rows(lg, ids, role_of=None, status_of=None) -> pd.DataFrame:
    rows = []
    for pid in ids:
        p = lg.players.get(pid)
        if p is None:
            continue
        b = batting_line(p.batting.get("all", {})) if p.batting else {}
        pt = pitching_line(p.pitching.get("all", {}), lg.lg.get("fip_const", 3.15)) if p.pitching else {}
        row = {"pid": pid, "Name": p.name + (" *" if p.synthetic else "")}
        if role_of is not None:
            row["Role"] = role_of.get(pid, "")
        if status_of is not None:
            row["Status"] = status_of.get(pid, "")
        row.update({"Pos": p.pos, "B": p.bats, "T": p.throws, "Age": p.age if p.age else None,
                    "Team(stats)": p.orig_team or ""})
        r0 = lambda v: round(v) if isinstance(v, (int, float)) else v   # weighted counts -> whole numbers
        row.update({"PA": r0(b.get("PA")), "AVG": b.get("AVG"), "OBP": b.get("OBP"), "SLG": b.get("SLG"),
                    "HR": r0(b.get("HR")), "wOBA": b.get("wOBA"), "SB": r0(b.get("SB")),
                    "Off runs/600": round(batter_value(p, lg.lg), 1) if p.batting else None})
        row.update({"IP": round(pt.get("IP"), 1) if pt else None, "ERA": pt.get("ERA"), "FIP": pt.get("FIP"),
                    "K%": pt.get("K%") if pt else b.get("K%"), "BB%": pt.get("BB%") if pt else b.get("BB%"),
                    "SV": r0(pt.get("SV")), "Pit runs/200BF": round(pitcher_value(p, lg.lg), 1) if p.pitching else None})
        pj = p.proj or {}
        row["Proj wOBA"] = (pj.get("bat") or {}).get("wOBA")
        row["Proj FIP"] = (pj.get("pit") or {}).get("FIP")
        row["Speed"] = p.speed
        rows.append(row)
    return pd.DataFrame(rows)


class PlayerDialog(QDialog):
    def __init__(self, app: AppState, pid: int, parent=None):
        super().__init__(parent)
        lg = app.league
        p = lg.players[pid]
        self.setWindowTitle(p.name)
        self.resize(900, 620)
        lay = QVBoxLayout(self)
        team = lg.team_of(pid) or "free agent"
        flds = ", ".join(f"{k} ({v.get('inn', 0):.0f} inn)" for k, v in sorted(p.fielding.items(),
                                                                                key=lambda kv: -kv[1].get('inn', 0)))
        head = QLabel(f"<h2>{p.name}{' (synthetic)' if p.synthetic else ''}</h2>"
                      f"<b>{team}</b> &nbsp; Pos {p.pos} &nbsp; Bats {p.bats} / Throws {p.throws} &nbsp; "
                      f"Age {p.age or '-'} &nbsp; Sprint speed {p.speed or '-'} ft/s<br>Positions played: {flds or '-'}"
                      + (f"<br><i>{p.notes}</i>" if p.notes else ""))
        head.setWordWrap(True)
        lay.addWidget(head)
        tabs = QTabWidget()
        lay.addWidget(tabs)
        R, M = app.ratings()
        note = QLabel(f"Counting stats are season-weighted totals ({', '.join(map(str, lg.meta.get('stats_seasons', [])))})."
                      " Ratings use the current Assumptions tab settings.")
        note.setWordWrap(True)
        lay.addWidget(note)
        hitter = bool(p.batting or p.mle_bat or (p.proj or {}).get("bat"))
        pitcher = bool(p.pitching or p.mle_pit or (p.proj or {}).get("pit"))
        if p.batting:
            rows = []
            for key, lab in (("all", "Overall"), ("vL", "vs LHP"), ("vR", "vs RHP")):
                if p.batting.get(key):
                    rows.append({"Split": lab, **batting_line(p.batting[key])})
            t = DataTable()
            t.set_df(pd.DataFrame(rows))
            tabs.addTab(t, "Batting")
        if hitter:
            d = R.describe_batter(pid)
            t2 = DataTable()
            t2.set_df(pd.DataFrame([{"Rating": k, "Value": v} for k, v in d.items()]))
            tabs.addTab(t2, "Sim batting ratings")
            rb = R.bat(pid)
            c = Canvas(8, 3)
            draw_profile(c.fig, "Simulation batted-ball profile (non-HR, regressed)", rb.types, rb.spray)
            tabs.addTab(c, "Batted-ball chart")
        if p.pitching:
            rows = []
            for key, lab in (("all", "Overall"), ("vL", "vs LHB"), ("vR", "vs RHB")):
                if p.pitching.get(key):
                    rows.append({"Split": lab, **pitching_line(p.pitching[key], lg.lg.get("fip_const", 3.15))})
            t = DataTable()
            t.set_df(pd.DataFrame(rows).drop(columns=["IPs"], errors="ignore"))
            tabs.addTab(t, "Pitching")
        if pitcher:
            d = R.describe_pitcher(pid)
            t2 = DataTable()
            t2.set_df(pd.DataFrame([{"Rating": k, "Value": v} for k, v in d.items()]))
            tabs.addTab(t2, "Sim pitching ratings")
        sc = []
        for lab, prof in (("as batter", p.bb_bat), ("as pitcher", p.bb_pit)):
            if prof:
                sc.append({"Profile": lab, **{k: v for k, v in prof.items()}})
        if sc:
            t = DataTable()
            df = pd.DataFrame(sc).rename(columns={"gb": "GB%", "ld": "LD%", "fb": "FB%", "pu": "PU%", "pull": "Pull%",
                                                  "cent": "Cent%", "oppo": "Oppo%", "hard": "Hard%",
                                                  "barrel": "Barrel", "n": "BBE"})
            t.set_df(df)
            tabs.addTab(t, "Statcast")
        extra = projection_rows(p, lg)
        if extra is not None:
            tabs.addTab(extra, "Projection && minors")
        if p.fielding:
            rows = []
            for pos, f in sorted(p.fielding.items(), key=lambda kv: -kv[1].get("inn", 0)):
                srd, err, arm = R.fld(pid, pos)
                rows.append({"Pos": pos, "Inn": f.get("inn"), "Chances": f.get("ch"), "E": f.get("e"),
                             "OAA": f.get("oaa"), "Succ-rate diff": f.get("srd"), "Arm mph": f.get("arm"),
                             "Pop time": f.get("pop"), "Sim srd": srd, "Sim err/ch": err, "Sim arm z": arm})
            t = DataTable()
            t.set_df(pd.DataFrame(rows))
            tabs.addTab(t, "Fielding")


def projection_rows(p, lg):
    """Widget comparing MLB stats, translated minor-league stats and the imported projection (or None)."""
    proj = p.proj or {}
    if not (proj.get("bat") or proj.get("pit") or p.mle_bat or p.mle_pit):
        return None
    from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget
    w = QWidget()
    v = QVBoxLayout(w)
    sysname = proj.get("system", "")
    for kind, mlb, mle in (("bat", p.batting.get("all"), p.mle_bat), ("pit", p.pitching.get("all"), p.mle_pit)):
        q = proj.get(kind)
        if not (q or mle):
            continue
        rows = []
        conv = (lambda c: batting_line(c)) if kind == "bat" else \
            (lambda c: pitching_line(c, lg.lg.get("fip_const", 3.15)))
        if mlb:
            rows.append({"Source": "MLB stats (season-weighted)", **conv(mlb)})
        if mle:
            rows.append({"Source": "Minor leagues, MLB-equivalent (weighted)", **conv(mle)})
        if q:
            qq = dict(q)
            if kind == "pit" and "IP" in qq:
                qq["OUTS"] = qq["IP"] * 3     # projection IP are decimal innings
            rows.append({"Source": f"Projection ({sysname})", **conv(qq)})
        v.addWidget(QLabel(f"<b>{'Batting' if kind == 'bat' else 'Pitching'}</b>"))
        t = DataTable(hidden=())
        t.set_df(pd.DataFrame(rows).drop(columns=["IPs"], errors="ignore"))
        v.addWidget(t)
    info = p.mle_info or {}
    if info:
        txt = "; ".join(f"{'PA' if k == 'bat' else 'BF'} {', '.join(f'{lv}: {n:.0f}' for lv, n in sorted(d.items()))}"
                        for k, d in info.items())
        lab = QLabel("Raw minor-league playing time - " + txt)
        lab.setWordWrap(True)
        v.addWidget(lab)
    v.addWidget(QLabel("How these are combined is set on the Assumptions tab (Talent source, minor-league weight)."))
    return w
