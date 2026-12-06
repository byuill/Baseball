"""Results tab: summaries of the latest (or any saved) simulation."""
from __future__ import annotations

import os
import subprocess
import sys

import pandas as pd
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
                               QSplitter, QTabWidget, QVBoxLayout, QWidget)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont

from ..engine.results import (batting_table, format_box, games_table, league_summary, pitching_table, suite_table,
                              team_table)
from .common import AppState, DataTable, info_box
from .plots import Canvas, draw_spray


def _mono():
    f = QFont("Monospace")
    f.setStyleHint(QFont.TypeWriter)
    return f


class FilterTable(QWidget):
    """DataTable with a text filter over a chosen column."""

    def __init__(self, col="Name"):
        super().__init__()
        self.col = col
        self.full = pd.DataFrame()
        self.box = QLineEdit()
        self.box.setPlaceholderText(f"filter {col} / Team ...")
        self.box.textChanged.connect(self.apply)
        self.table = DataTable()
        b = QPushButton("Export CSV...")
        b.clicked.connect(self.export)
        h = QHBoxLayout()
        h.addWidget(self.box)
        h.addWidget(b)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.addLayout(h)
        v.addWidget(self.table)

    def set_df(self, df):
        self.full = df
        self.apply()

    def apply(self):
        df = self.full
        t = self.box.text().strip().lower()
        if t and not df.empty:
            mask = pd.Series(False, index=df.index)
            for c in (self.col, "Team", "Away", "Home", "away", "home"):
                if c in df.columns:
                    mask |= df[c].astype(str).str.lower().str.contains(t, regex=False)
            df = df[mask]
        self.table.set_df(df)

    def export(self):
        fn, _ = QFileDialog.getSaveFileName(self, "Export CSV", "table.csv", "CSV (*.csv)")
        if fn:
            self.full.to_csv(fn, index=False)


class ResultsTab(QWidget):
    def __init__(self, app: AppState):
        super().__init__()
        self.app = app
        self.res = None
        top = QHBoxLayout()
        self.header = QLabel("No simulation results yet - run one on the Simulate tab.")
        self.header.setWordWrap(True)
        b_open = QPushButton("Open output folder")
        b_open.clicked.connect(self.open_folder)
        self.b_watch = QPushButton("Watch game in Pixel Park (retro)")
        self.b_watch.setToolTip("Animated 1980s-style replay of the single game (keys: space, arrows)")
        self.b_watch.setEnabled(False)
        self.b_watch.clicked.connect(lambda: self.watch())
        self._viewers = []
        top.addWidget(self.header, 1)
        top.addWidget(self.b_watch)
        top.addWidget(b_open)
        self.tabs = QTabWidget()
        # summary
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setFont(_mono())
        self.tabs.addTab(self.summary, "Summary")
        self.standings = FilterTable("Team")
        self.tabs.addTab(self.standings, "Standings / teams")
        self.suite = FilterTable("Matchup")
        self.tabs.addTab(self.suite, "Suite matchups")
        self.bat = FilterTable("Name")
        self.tabs.addTab(self.bat, "Batting")
        self.pit = FilterTable("Name")
        self.tabs.addTab(self.pit, "Pitching")
        self.games = FilterTable("away")
        self.tabs.addTab(self.games, "Game log")
        # box score
        bw = QWidget()
        bv = QVBoxLayout(bw)
        self.box = QPlainTextEdit()
        self.box.setReadOnly(True)
        self.box.setFont(_mono())
        self.pbp = QPlainTextEdit()
        self.pbp.setReadOnly(True)
        self.pbp.setFont(_mono())
        sp = QSplitter(Qt.Vertical)
        sp.addWidget(self.box)
        sp.addWidget(self.pbp)
        bv.addWidget(sp)
        self.tabs.addTab(bw, "Box score / play-by-play")
        # charts
        cw = QWidget()
        cv = QVBoxLayout(cw)
        ch = QHBoxLayout()
        self.chart = QComboBox()
        self.chart.addItems(["Win distribution", "Runs scored vs allowed", "Run distribution per game",
                             "Spray chart (logged batted balls)"])
        self.chart.currentIndexChanged.connect(self.draw_chart)
        self.chart_team = QComboBox()
        self.chart_team.currentIndexChanged.connect(self.draw_chart)
        ch.addWidget(QLabel("Chart:"))
        ch.addWidget(self.chart)
        ch.addWidget(QLabel("Team / batter:"))
        ch.addWidget(self.chart_team, 1)
        cv.addLayout(ch)
        self.canvas = Canvas(9, 5)
        cv.addWidget(self.canvas, 1)
        self.tabs.addTab(cw, "Charts")
        v = QVBoxLayout(self)
        v.addLayout(top)
        v.addWidget(self.tabs, 1)
        app.results_ready.connect(self.show_results)
        app.watch_game.connect(self.watch)

    # ------------------------------------------------------------------
    def show_results(self, res):
        self.res = res
        lg = self.app.league
        reps = res.reps
        if not reps:
            self.header.setText("Simulation produced no results (cancelled?).")
            return
        cfg = res.config
        n_games = sum(len(r["games"]) for r in reps)
        self.header.setText(f"<b>{cfg.mode.title()}</b> - {len(reps)} replicate(s), {n_games} games, "
                            f"{res.elapsed:.1f} s" + (f" - logged to <i>{res.out_dir}</i>" if res.out_dir else "")
                            + (" <b>(cancelled - partial)</b>" if res.cancelled else ""))
        tt = team_table(reps, lg)
        self.standings.set_df(tt)
        st = suite_table(reps, lg) if reps[0].get("mode") == "suite" else pd.DataFrame()
        self.suite.set_df(st)
        self.bat.set_df(batting_table(reps, lg))
        self.pit.set_df(pitching_table(reps, lg))
        gt = games_table(reps, lg)
        if not gt.empty and len(gt) > 20000:
            gt = gt.head(20000)
        self.games.set_df(gt)
        # summary text
        summ = league_summary(reps, lg)
        lines = [f"League environment over {summ['games']} games (simulated vs real league rates):", ""]
        for k, v in summ.items():
            lines.append(f"  {k:<26}{v:.4f}" if isinstance(v, float) else f"  {k:<26}{v}")
        s = self.app.settings
        lines += ["", f"Assumptions: PA={s.pa_method} BABIP={s.babip_method} BB-type={s.bb_method} "
                      f"regression x{s.regression_scale} platoon={s.platoon_mode} parks={s.park_effects} "
                      f"bip={s.bip_model} defense x{s.defense_weight}", ""]
        if not st.empty:
            lines.append("Suite matchups:")
            lines.append(st.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        elif not tt.empty:
            cols = [c for c in ("Team", "W", "L", "W sd", "W min", "W max", "RS", "RA", "Pyth%", "Playoff%",
                                "Division%") if c in tt.columns]
            lines.append("Teams (mean over replicates):")
            lines.append(tt[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        self.summary.setPlainText("\n".join(lines))
        # box score
        single = cfg.mode == "game" and cfg.replicates <= 1
        self.b_watch.setEnabled(bool(res.game and res.game.get("events")))
        if res.game:
            self.box.setPlainText(("" if single else "Last game played:\n\n") + format_box(res.game, lg))
            self.pbp.setPlainText("\n".join(res.game.get("pbp") or ["(play-by-play not logged)"]))
        else:
            pbp = [x for r in reps for x in r.get("pbp", [])]
            self.box.setPlainText("Box scores are shown for single-game runs (N = 1). Every game's line score is "
                                  "in the Game log; per-player game logs are saved in the output folder.")
            self.pbp.setPlainText("\n\n".join(f"===== {gid}: {a} @ {h}\n" + "\n".join(ls)
                                              for gid, a, h, ls in pbp[:200]) or "(enable play-by-play logging)")
        # chart selectors
        self.chart_team.blockSignals(True)
        self.chart_team.clear()
        self.chart_team.addItem("All", None)
        for t in sorted(tt["Team"]) if not tt.empty else []:
            self.chart_team.addItem(t, t)
        bbs = [b for r in reps for b in r.get("batted_balls", [])]
        bats = sorted({b[2] for b in bbs}, key=lambda p: lg.players[p].name if p in lg.players else str(p))
        for pid in bats[:600]:
            if pid in lg.players:
                self.chart_team.addItem(f"batter: {lg.players[pid].name}", pid)
        self.chart_team.blockSignals(False)
        self.tabs.setCurrentIndex(6 if single else (2 if not st.empty else 0))
        self.draw_chart()

    def watch(self, game=None):
        """Open a single game (default: the one just simulated) in the retro viewer window."""
        if not isinstance(game, dict):
            game = self.res.game if self.res is not None else None
        if not game or not game.get("events"):
            info_box(self, "Pixel Park", "The retro viewer replays single games: run a single game with N = 1 "
                                         "on the Simulate tab, then press this button.")
            return None
        from .retro_viewer import open_viewer
        w = open_viewer(game, self.app.league, self, autoplay=True)
        self._viewers = [x for x in self._viewers if x.isVisible()] + [w]
        return w

    def draw_chart(self):
        res = self.res
        if res is None or not res.reps:
            return
        lg = self.app.league
        reps = res.reps
        self.canvas.clear()
        fig = self.canvas.fig
        kind = self.chart.currentText()
        sel = self.chart_team.currentData()
        if kind == "Win distribution":
            ax = fig.add_subplot(111)
            tt = team_table(reps, lg)
            if len(reps) > 1 and isinstance(sel, str):
                w = [r["standings"][sel]["W"] for r in reps if sel in r["standings"]]
                ax.hist(w, bins=min(30, max(5, len(set(w)))), color="#1f77b4")
                ax.set_title(f"{sel}: wins over {len(w)} replicates")
                ax.set_xlabel("Wins")
            elif not tt.empty:
                tt = tt.sort_values("W")
                ax.barh(tt["Team"], tt["W"], xerr=tt["W sd"], color="#1f77b4", alpha=0.85)
                ax.set_xlabel("Mean wins (bars = +/- 1 sd across replicates)")
                ax.tick_params(axis="y", labelsize=7)
        elif kind == "Runs scored vs allowed":
            ax = fig.add_subplot(111)
            tt = team_table(reps, lg)
            if not tt.empty:
                ax.scatter(tt["RA"], tt["RS"], c=tt["Win%"], cmap="RdYlGn")
                for _, r in tt.iterrows():
                    ax.annotate(r["Team"], (r["RA"], r["RS"]), fontsize=7)
                lo, hi = min(tt["RA"].min(), tt["RS"].min()), max(tt["RA"].max(), tt["RS"].max())
                ax.plot([lo, hi], [lo, hi], "k--", lw=0.7)
                ax.set_xlabel("Runs allowed")
                ax.set_ylabel("Runs scored")
        elif kind == "Run distribution per game":
            ax = fig.add_subplot(111)
            runs = []
            for r in reps:
                for g in r["games"]:
                    if sel is None or not isinstance(sel, str):
                        runs += [g["away_runs"], g["home_runs"]]
                    elif g["away"] == sel:
                        runs.append(g["away_runs"])
                    elif g["home"] == sel:
                        runs.append(g["home_runs"])
            if runs:
                mx = max(runs)
                ax.hist(runs, bins=range(0, mx + 2), color="#ff7f0e", align="left", rwidth=0.85, density=True)
                ax.set_xlabel("Runs in a game")
                ax.set_ylabel("Share of games")
                ax.set_title(f"{sel or 'All teams'}: mean {sum(runs) / len(runs):.2f} runs/game")
        else:
            ax = fig.add_subplot(111)
            bbs = [b for r in reps for b in r.get("batted_balls", [])]
            if isinstance(sel, int):
                bbs = [b for b in bbs if b[2] == sel]
                title = lg.players[sel].name
            elif isinstance(sel, str):
                ids = set(lg.teams[sel].roster + lg.teams[sel].reserves) if sel in lg.teams else set()
                bbs = [b for b in bbs if b[2] in ids]
                title = sel
            else:
                title = "All batted balls"
            bbs = bbs[-3000:]
            res_map = lambda r: r if r in ("1B", "2B", "3B", "HR", "E") else "out"
            draw_spray(ax, [(b[4], b[6], b[7], res_map(b[9])) for b in bbs], None,
                       f"{title} ({len(bbs)} batted balls)" if bbs else
                       "No batted balls logged - tick 'Record every batted ball' on the Simulate tab")
        self.canvas.draw()

    def open_folder(self):
        if not self.res or not self.res.out_dir:
            return
        p = str(self.res.out_dir)
        try:
            if sys.platform.startswith("win"):
                os.startfile(p)  # noqa
            elif sys.platform == "darwin":
                subprocess.Popen(["open", p])
            else:
                subprocess.Popen(["xdg-open", p])
        except Exception:
            self.header.setText(self.header.text() + f"  [{p}]")
