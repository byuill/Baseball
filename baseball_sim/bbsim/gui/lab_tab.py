"""Matchup Lab: inspect how one plate appearance is modelled, and compare combination methods."""
from __future__ import annotations

import pandas as pd
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton,
                               QSplitter, QTabWidget, QVBoxLayout, QWidget)
from PySide6.QtCore import Qt

from ..engine.matchup import POS_BIP_SHARE, MatchupModel
from ..engine.ratings import Ratings
from ..engine.settings import COMBINE_LABELS, COMBINE_METHODS
from ..model.constants import WOBA_W
from .common import AppState, DataTable, error_box
from .plots import Canvas

SHORT = {"odds_ratio": "Odds ratio (Log5)", "average": "Arithmetic mean", "weighted": "Weighted mean",
         "geometric": "Geometric mean", "batter": "Batter only", "pitcher": "Pitcher only", "league": "League only"}
SHOW = ["K", "BB", "HBP", "HR", "1B", "2B", "3B", "BIP out", "AVG", "OBP", "SLG", "model BABIP", "GB%", "LD%",
        "FB%", "Hard%", "Pull%", "Oppo%"]


def team_defense_srd(R: Ratings, lg, abbr: str) -> float:
    """BIP-share-weighted success-rate differential of a team's regular fielders (vs RHP lineup)."""
    t = lg.teams.get(abbr)
    if t is None:
        return 0.0
    srd = 0.0
    for pid, pos in t.lineup_R:
        if pos in POS_BIP_SHARE:
            srd += POS_BIP_SHARE[pos] * R.fld(pid, pos)[0]
    return srd


def woba(d: dict, lg) -> float:
    return sum(WOBA_W.get(k, 0) * d[k] for k in ("BB", "HBP", "1B", "2B", "3B", "HR"))


class PlayerPicker(QWidget):
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.team = QComboBox()
        self.player = QComboBox()
        self.player.setMinimumWidth(220)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.team)
        h.addWidget(self.player, 1)
        self.lg = None
        self.team.currentIndexChanged.connect(self.fill)

    def load(self, lg):
        self.lg = lg
        self.team.blockSignals(True)
        self.team.clear()
        for a in sorted(lg.teams):
            self.team.addItem(a, a)
        self.team.addItem("Free agents", "FA")
        self.team.blockSignals(False)
        self.fill()

    def fill(self):
        lg = self.lg
        self.player.clear()
        if lg is None:
            return
        t = self.team.currentData()
        if t is None:
            return
        if t == "FA":
            ids = lg.free_agents()
        else:
            tm = lg.teams[t]
            ids = tm.roster + tm.reserves
        if self.kind == "pit":   # real pitchers first, most batters faced first
            ids = sorted(ids, key=lambda i: (lg.players[i].pos not in ("P", "TWP"), -lg.players[i].bf)
                         if i in lg.players else (True, 0))
        else:
            ids = sorted(ids, key=lambda i: -lg.players[i].pa if i in lg.players else 0)
        for pid in ids:
            p = lg.players.get(pid)
            if p is None:
                continue
            if self.kind == "bat" and (not p.batting or (p.pos == "P" and p.pa < 30)):
                continue
            if self.kind == "pit" and (not p.pitching or (p.pos not in ("P", "TWP") and p.bf < 30)):
                continue
            extra = f"{p.bats}" if self.kind == "bat" else f"{p.throws}HP"
            self.player.addItem(f"{p.name} ({p.pos}, {extra})", pid)

    def pid(self):
        return self.player.currentData()


class LabTab(QWidget):
    def __init__(self, app: AppState):
        super().__init__()
        self.app = app
        box = QGroupBox("Plate appearance")
        f = QFormLayout(box)
        self.bat = PlayerPicker("bat")
        self.pit = PlayerPicker("pit")
        self.park = QComboBox()
        self.defense = QComboBox()
        self.home = QCheckBox("Batter is on the home team")
        f.addRow("Batter", self.bat)
        f.addRow("Pitcher", self.pit)
        f.addRow("Ballpark", self.park)
        f.addRow("Fielding team", self.defense)
        f.addRow("", self.home)
        h = QHBoxLayout()
        b1 = QPushButton("Analyze matchup")
        b1.clicked.connect(self.analyze)
        b2 = QPushButton("Pitcher vs a lineup")
        b2.clicked.connect(self.vs_lineup)
        self.lineup_team = QComboBox()
        h.addWidget(b1)
        h.addWidget(b2)
        h.addWidget(QLabel("lineup of"))
        h.addWidget(self.lineup_team)
        h.addStretch()
        f.addRow(h)
        note = QLabel("Expected outcome probabilities for one PA under the current Assumptions (Assumptions tab), "
                      "and the same PA under every way of combining the batter's and pitcher's distributions. "
                      "'Batter'/'Pitcher'/'League' rows are the inputs being combined (regressed, platoon- and "
                      "park-adjusted).")
        note.setWordWrap(True)
        self.tabs = QTabWidget()
        self.main = DataTable(hidden=())
        self.methods = DataTable(hidden=())
        self.lineup = DataTable(hidden=())
        self.canvas = Canvas(8, 4)
        self.tabs.addTab(self.methods, "Combination methods compared")
        self.tabs.addTab(self.main, "Full breakdown")
        self.tabs.addTab(self.canvas, "Chart")
        self.tabs.addTab(self.lineup, "Pitcher vs lineup")
        v = QVBoxLayout(self)
        v.addWidget(box)
        v.addWidget(note)
        v.addWidget(self.tabs, 1)
        app.league_changed.connect(self.reload)
        app.roster_changed.connect(self.refresh_lists)

    def reload(self):
        lg = self.app.league
        if lg is None:
            return
        self.bat.load(lg)
        self.pit.load(lg)
        if len(lg.teams) > 1:
            self.pit.team.setCurrentIndex(1)
        self.park.clear()
        for pid, p in sorted(lg.parks.items(), key=lambda kv: kv[1].name):
            self.park.addItem(p.name + (f" ({p.team})" if p.team else ""), pid)
        self.park.setCurrentIndex(max(self.park.findData(0), 0))
        for c in (self.defense, self.lineup_team):
            c.clear()
            if c is self.defense:
                c.addItem("League-average defense", None)
            for a in sorted(lg.teams):
                c.addItem(a, a)
        self.defense.setCurrentIndex(0)

    def refresh_lists(self):
        if self.app.league:
            self.bat.fill()
            self.pit.fill()

    # ------------------------------------------------------------------
    def _inputs(self):
        lg = self.app.league
        if lg is None:
            error_box(self, "No league", "Load a league first.")
            return None
        b, p = self.bat.pid(), self.pit.pid()
        if b is None or p is None:
            error_box(self, "Matchup", "Choose a batter and a pitcher.")
            return None
        return lg, b, p, lg.parks.get(self.park.currentData())

    def analyze(self):
        x = self._inputs()
        if x is None:
            return
        lg, bid, pid, park = x
        R, M = self.app.ratings()
        srd = team_defense_srd(R, lg, self.defense.currentData()) if self.defense.currentData() else 0.0
        home = self.home.isChecked()
        b, p = R.bat(bid), R.pit(pid)
        base = M.breakdown(b, p, park, home, srd)
        # rows for inputs (the distributions being combined)
        mu = M.matchup(b, p, park, home)
        ph = p.throws
        bh = b.bats if b.bats in ("L", "R") else ("R" if ph == "L" else "L")
        names = ("K", "BB", "HBP", "HR", "BIP")
        rows = [{"Source": "Batter (vs this hand)", **dict(zip(names, b.pa[ph]))},
                {"Source": "Pitcher (vs this side)", **dict(zip(names, p.pa[bh]))},
                {"Source": f"League ({bh} vs {ph})", **dict(zip(names, R.lg_pa[(bh, ph)]))}]
        rows_m = []
        s0 = self.app.settings
        for m in COMBINE_METHODS:
            if m == s0.pa_method:
                d = base
            else:
                s = s0.copy(pa_method=m, babip_method=m, bb_method=m, contact_method=m)
                R2 = Ratings(lg, s)
                M2 = MatchupModel(R2)
                d = M2.breakdown(R2.bat(bid), R2.pit(pid), park, home,
                                 team_defense_srd(R2, lg, self.defense.currentData())
                                 if self.defense.currentData() else 0.0)
            rows_m.append({"Source": COMBINE_LABELS.get(m, m) + (" (current)" if m == s0.pa_method else ""),
                           **{k: d[k] for k in SHOW}, "wOBA": woba(d, lg)})
        df = pd.DataFrame(rows + rows_m)
        self.methods.set_df(df)
        self.main.set_df(pd.DataFrame([{"Quantity": k, "Value": v} for k, v in base.items()] +
                                      [{"Quantity": "wOBA", "Value": woba(base, lg)},
                                       {"Quantity": "fielding srd", "Value": srd},
                                       {"Quantity": "park HR factor (this side)",
                                        "Value": park.factor("hr", bh) if park else 1.0}]))
        # chart
        self.canvas.clear()
        ax = self.canvas.fig.add_subplot(111)
        keys = ["K", "BB", "HBP", "1B", "2B", "3B", "HR", "BIP out"]
        colors = ["#7f7f7f", "#2ca02c", "#98df8a", "#1f77b4", "#ff7f0e", "#9467bd", "#d62728", "#c7c7c7"]
        labels = [SHORT.get(m, m) + (" *" if m == s0.pa_method else "") for m in COMBINE_METHODS]
        left = [0.0] * len(rows_m)
        for k, c in zip(keys, colors):
            vals = [r[k] for r in rows_m]
            ax.barh(labels, vals, left=left, color=c, label=k)
            left = [a + v for a, v in zip(left, vals)]
        ax.set_xlim(0, 1)
        ax.legend(ncol=8, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False)
        ax.set_xlabel("Probability of PA outcome")
        ax.tick_params(axis="y", labelsize=8)
        self.canvas.fig.suptitle(f"{lg.players[bid].name} vs {lg.players[pid].name}"
                                 f" at {park.name if park else 'neutral'}", fontsize=9, y=0.99)
        self.canvas.draw()
        self.tabs.setCurrentIndex(0)

    def vs_lineup(self):
        x = self._inputs()
        if x is None:
            return
        lg, _, pid, park = x
        team = self.lineup_team.currentData()
        if not team:
            return
        R, M = self.app.ratings()
        p = R.pit(pid)
        t = lg.teams[team]
        lu = t.lineup_L if p.throws == "L" and t.lineup_L else t.lineup_R
        srd = team_defense_srd(R, lg, self.defense.currentData()) if self.defense.currentData() else 0.0
        rows = []
        for k, (bid, pos) in enumerate(lu):
            d = M.breakdown(R.bat(bid), p, park, self.home.isChecked(), srd)
            rows.append({"#": k + 1, "Batter": lg.players[bid].name, "Pos": pos, "Bats": lg.players[bid].bats,
                         **{c: d[c] for c in SHOW[:11]}, "wOBA": woba(d, lg)})
        df = pd.DataFrame(rows)
        if not df.empty:
            mean = {"#": "", "Batter": "Lineup mean", "Pos": "", "Bats": ""}
            mean.update({c: df[c].mean() for c in df.columns if c not in mean})
            df = pd.concat([df, pd.DataFrame([mean])], ignore_index=True)
        self.lineup.set_df(df)
        self.tabs.setCurrentIndex(3)
