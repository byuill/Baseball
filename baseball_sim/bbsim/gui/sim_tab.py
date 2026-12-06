"""Simulate tab: single games, seasons and user-designed suites."""
from __future__ import annotations

import itertools
import json
import os

from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QAbstractItemView, QPlainTextEdit,
                               QProgressBar, QPushButton, QRadioButton, QSpinBox, QStackedWidget, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from .. import paths
from ..engine.runner import RunConfig, run
from .common import AppState, Worker, error_box, info_box

HOME_PARK = "home"


def park_combo(lg, include_home=True):
    c = QComboBox()
    if include_home:
        c.addItem("Home team's park", HOME_PARK)
    if lg:
        for pid, p in sorted(lg.parks.items(), key=lambda kv: kv[1].name):
            c.addItem(f"{p.name}" + (f" ({p.team})" if p.team else ""), pid)
    return c


class SimTab(QWidget):
    def __init__(self, app: AppState):
        super().__init__()
        self.app = app
        self.worker = None
        modes = QHBoxLayout()
        self.mode_group = QButtonGroup(self)
        self.stack = QStackedWidget()
        for i, lab in enumerate(("Single game", "Season(s)", "Suite of games")):
            r = QRadioButton(lab)
            self.mode_group.addButton(r, i)
            modes.addWidget(r)
        modes.addStretch()
        self.mode_group.idClicked.connect(self.stack.setCurrentIndex)
        self.stack.addWidget(self._game_page())
        self.stack.addWidget(self._season_page())
        self.stack.addWidget(self._suite_page())
        self.mode_group.button(0).setChecked(True)

        common = QGroupBox("Run")
        cf = QFormLayout(common)
        self.seed = QLineEdit()
        self.seed.setPlaceholderText("blank = random")
        cf.addRow("Random seed", self.seed)
        self.workers = QSpinBox()
        self.workers.setRange(1, max(os.cpu_count() or 1, 1))
        self.workers.setValue(max(min((os.cpu_count() or 2) - 1, 8), 1))
        cf.addRow("Parallel processes (replicates)", self.workers)
        self.keep_logs = QCheckBox("Record every game's player box-score lines")
        self.keep_logs.setChecked(True)
        cf.addRow("", self.keep_logs)
        self.pbp = QCheckBox("Record play-by-play for every game")
        cf.addRow("", self.pbp)
        self.bbl = QCheckBox("Record every batted ball (spray charts)")
        cf.addRow("", self.bbl)
        self.name = QLineEdit()
        self.name.setPlaceholderText("optional run name (output folder)")
        cf.addRow("Run name", self.name)
        h = QHBoxLayout()
        self.b_run = QPushButton("Run simulation")
        self.b_run.setStyleSheet("font-weight: bold; padding: 6px 18px;")
        self.b_cancel = QPushButton("Cancel")
        self.b_cancel.setEnabled(False)
        self.b_run.clicked.connect(self.start)
        self.b_cancel.clicked.connect(lambda: self.worker and self.worker.cancel())
        h.addWidget(self.b_run)
        h.addWidget(self.b_cancel)
        h.addStretch()
        cf.addRow(h)
        self.progress = QProgressBar()
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.assume = QLabel()
        self.assume.setWordWrap(True)

        v = QVBoxLayout(self)
        v.addLayout(modes)
        v.addWidget(self.stack)
        v.addWidget(common)
        v.addWidget(self.assume)
        v.addWidget(self.progress)
        v.addWidget(self.log, 1)
        app.league_changed.connect(self.reload)
        app.roster_changed.connect(self.refresh_starters)
        app.settings_changed.connect(self.show_assumptions)
        self.show_assumptions()

    # ------------------------------------------------------------------ pages
    def _game_page(self):
        w = QGroupBox("Single game")
        f = QFormLayout(w)
        self.g_away, self.g_home = QComboBox(), QComboBox()
        self.g_away_sp, self.g_home_sp = QComboBox(), QComboBox()
        self.g_park = QComboBox()
        self.g_reps = QSpinBox()
        self.g_reps.setRange(1, 100000)
        self.g_reps.setValue(1)
        self.g_away.currentIndexChanged.connect(self.refresh_starters)
        self.g_home.currentIndexChanged.connect(self.refresh_starters)
        f.addRow("Away team", self._pair(self.g_away, QLabel("starter"), self.g_away_sp))
        f.addRow("Home team", self._pair(self.g_home, QLabel("starter"), self.g_home_sp))
        f.addRow("Ballpark", self.g_park)
        f.addRow("Play this game N times", self.g_reps)
        self.g_watch = QCheckBox("Watch it in the Pixel Park retro viewer when it finishes (N = 1)")
        self.g_watch.setChecked(True)
        f.addRow("", self.g_watch)
        f.addRow(QLabel("N = 1 shows a full box score and play-by-play; N > 1 gives win probabilities "
                        "and run distributions for the matchup."))
        return w

    def _season_page(self):
        w = QGroupBox("Season")
        f = QFormLayout(w)
        self.s_reps = QSpinBox()
        self.s_reps.setRange(1, 10000)
        self.s_reps.setValue(10)
        f.addRow("Number of seasons (replicates)", self.s_reps)
        self.s_sched = QComboBox()
        self.s_sched.addItem("League schedule (downloaded)", "league")
        self.s_sched.addItem("Generated balanced schedule", "generated")
        f.addRow("Schedule", self.s_sched)
        self.s_games = QSpinBox()
        self.s_games.setRange(10, 200)
        self.s_games.setValue(162)
        f.addRow("Games per team (generated schedule)", self.s_games)
        f.addRow(QLabel("Season sims use the rotation with rest days, bullpen fatigue and regulars' rest days."))
        return w

    def _suite_page(self):
        w = QGroupBox("Suite: any list of games (each row = a matchup played N times)")
        v = QVBoxLayout(w)
        self.suite = QTableWidget(0, 5)
        self.suite.setHorizontalHeaderLabels(["Away", "Home", "Park", "Games", "Label"])
        self.suite.setSelectionBehavior(QAbstractItemView.SelectRows)
        v.addWidget(self.suite)
        h = QHBoxLayout()
        for lab, fn in (("Add row", lambda: self.add_row()), ("Remove selected", self.remove_rows),
                        ("Clear", lambda: self.suite.setRowCount(0)), ("Save suite...", self.save_suite),
                        ("Load suite...", self.load_suite)):
            b = QPushButton(lab)
            b.clicked.connect(fn)
            h.addWidget(b)
        h.addStretch()
        v.addLayout(h)
        g = QHBoxLayout()
        self.rr_teams = QListWidget()
        self.rr_teams.setSelectionMode(QAbstractItemView.MultiSelection)
        self.rr_teams.setMaximumHeight(90)
        self.rr_games = QSpinBox()
        self.rr_games.setRange(1, 1000)
        self.rr_games.setValue(10)
        b_rr = QPushButton("Add round robin of selected teams")
        b_rr.clicked.connect(self.round_robin)
        self.vs_team = QComboBox()
        b_vs = QPushButton("Add: team vs every other team")
        b_vs.clicked.connect(self.one_vs_all)
        g.addWidget(self.rr_teams, 2)
        col = QVBoxLayout()
        col.addWidget(QLabel("games per matchup"))
        col.addWidget(self.rr_games)
        col.addWidget(b_rr)
        hh = QHBoxLayout()
        hh.addWidget(self.vs_team)
        hh.addWidget(b_vs)
        col.addLayout(hh)
        g.addLayout(col, 1)
        v.addLayout(g)
        h2 = QHBoxLayout()
        self.su_reps = QSpinBox()
        self.su_reps.setRange(1, 10000)
        self.su_reps.setValue(1)
        h2.addWidget(QLabel("Replicates of the whole suite"))
        h2.addWidget(self.su_reps)
        h2.addStretch()
        v.addLayout(h2)
        return w

    @staticmethod
    def _pair(*ws):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        for x in ws:
            h.addWidget(x)
        return w

    # ------------------------------------------------------------------ helpers
    def reload(self):
        lg = self.app.league
        teams = sorted(lg.teams) if lg else []
        for c in (self.g_away, self.g_home, self.vs_team):
            c.blockSignals(True)
            c.clear()
            c.addItems(teams)
            c.blockSignals(False)
        if len(teams) > 1:
            self.g_home.setCurrentIndex(1)
        self.rr_teams.clear()
        self.rr_teams.addItems(teams)
        idx = self.g_park.currentIndex()
        new = park_combo(lg)
        self.g_park.clear()
        for i in range(new.count()):
            self.g_park.addItem(new.itemText(i), new.itemData(i))
        self.g_park.setCurrentIndex(max(idx, 0))
        has_sched = bool(lg and lg.schedule)
        self.s_sched.setCurrentIndex(0 if has_sched else 1)
        self.refresh_starters()

    def refresh_starters(self):
        lg = self.app.league
        for team_c, sp_c in ((self.g_away, self.g_away_sp), (self.g_home, self.g_home_sp)):
            sp_c.clear()
            sp_c.addItem("Auto (rotation #1)", None)
            if lg and team_c.currentText() in lg.teams:
                t = lg.teams[team_c.currentText()]
                for pid in t.rotation + [p for p in t.roster if p not in t.rotation and lg.players.get(p) and
                                         lg.players[p].pos in ("P", "TWP")]:
                    if pid in lg.players:
                        sp_c.addItem(lg.players[pid].name, pid)

    def show_assumptions(self):
        s = self.app.settings
        self.assume.setText(
            f"<b>Assumptions:</b> PA combine = {s.pa_method}, BABIP = {s.babip_method}, batted-ball = {s.bb_method}, "
            f"regression x{s.regression_scale}, platoon = {s.platoon_mode}, parks = "
            f"{'on' if s.park_effects else 'off'}, BIP model = {s.bip_model} (anchor {s.babip_anchor}), "
            f"defense x{s.defense_weight}, HFA {s.home_field_adv}.<br>"
            f"Talent = {s.talent_source}; projected usage = {s.projected_playing_time}; injuries = {s.stochastic_availability}; "
            f"learned actions = {s.action_calibration}. {self.app.default_description} (Edit on the Assumptions tab.)")

    def add_row(self, away=None, home=None, park=None, games=10, label=""):
        lg = self.app.league
        if lg is None:
            return
        r = self.suite.rowCount()
        self.suite.insertRow(r)
        teams = sorted(lg.teams)
        a, h = QComboBox(), QComboBox()
        a.addItems(teams)
        h.addItems(teams)
        if away:
            a.setCurrentText(away)
        if home:
            h.setCurrentText(home)
        elif len(teams) > 1:
            h.setCurrentIndex(1)
        pc = park_combo(lg)
        if park is not None:
            i = pc.findData(park)
            pc.setCurrentIndex(max(i, 0))
        g = QSpinBox()
        g.setRange(1, 100000)
        g.setValue(games)
        self.suite.setCellWidget(r, 0, a)
        self.suite.setCellWidget(r, 1, h)
        self.suite.setCellWidget(r, 2, pc)
        self.suite.setCellWidget(r, 3, g)
        self.suite.setItem(r, 4, QTableWidgetItem(label))

    def remove_rows(self):
        for r in sorted({i.row() for i in self.suite.selectedIndexes()}, reverse=True):
            self.suite.removeRow(r)

    def round_robin(self):
        teams = [it.text() for it in self.rr_teams.selectedItems()]
        n = self.rr_games.value()
        for a, b in itertools.combinations(teams, 2):
            self.add_row(a, b, games=(n + 1) // 2)
            self.add_row(b, a, games=n // 2)

    def one_vs_all(self):
        lg = self.app.league
        me = self.vs_team.currentText()
        n = self.rr_games.value()
        for t in sorted(lg.teams):
            if t != me:
                self.add_row(me, t, games=(n + 1) // 2)
                self.add_row(t, me, games=n // 2)

    def suite_items(self):
        items = []
        for r in range(self.suite.rowCount()):
            park = self.suite.cellWidget(r, 2).currentData()
            lab = self.suite.item(r, 4).text() if self.suite.item(r, 4) else ""
            items.append({"away": self.suite.cellWidget(r, 0).currentText(),
                          "home": self.suite.cellWidget(r, 1).currentText(),
                          "park": None if park == HOME_PARK else park,
                          "games": self.suite.cellWidget(r, 3).value(), "label": lab})
        return items

    def save_suite(self):
        fn, _ = QFileDialog.getSaveFileName(self, "Save suite", str(paths.ROOT / "suite.json"), "JSON (*.json)")
        if fn:
            with open(fn, "w") as f:
                json.dump(self.suite_items(), f, indent=2)

    def load_suite(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Load suite", str(paths.ROOT), "JSON (*.json)")
        if fn:
            with open(fn) as f:
                for it in json.load(f):
                    self.add_row(it["away"], it["home"], it.get("park"), it.get("games", 1), it.get("label", ""))

    # ------------------------------------------------------------------ run
    def start(self):
        lg = self.app.league
        if lg is None:
            error_box(self, "No league", "Load or build a league first (Data tab).")
            return
        if self.worker and self.worker.isRunning():
            return
        seed = int(self.seed.text()) if self.seed.text().strip().lstrip("-").isdigit() else None
        mode = self.mode_group.checkedId()
        s = self.app.settings.copy(log_pbp=self.pbp.isChecked(), log_batted_balls=self.bbl.isChecked())
        cfg = RunConfig(seed=seed, workers=self.workers.value(), keep_game_logs=self.keep_logs.isChecked(),
                        name=self.name.text().strip())
        schedule = None
        if mode == 0:
            park = self.g_park.currentData()
            cfg.mode = "game"
            cfg.away, cfg.home = self.g_away.currentText(), self.g_home.currentText()
            cfg.park = None if park == HOME_PARK else park
            cfg.away_sp, cfg.home_sp = self.g_away_sp.currentData(), self.g_home_sp.currentData()
            cfg.replicates = self.g_reps.value()
            if cfg.away == cfg.home:
                error_box(self, "Teams", "Choose two different teams.")
                return
        elif mode == 1:
            cfg.mode = "season"
            cfg.replicates = self.s_reps.value()
            if self.s_sched.currentData() == "generated" or not lg.schedule:
                import random
                from ..engine.season import generate_schedule
                schedule = generate_schedule(lg, random.Random(seed), self.s_games.value())
        else:
            cfg.mode = "suite"
            cfg.items = self.suite_items()
            cfg.replicates = self.su_reps.value()
            if not cfg.items:
                error_box(self, "Suite", "Add at least one row to the suite.")
                return
        league = lg
        if schedule is not None:
            from ..model.league import League
            league = League.from_dict(lg.to_dict())
            league.schedule = schedule
        self.log.clear()
        self.log.appendPlainText(f"Starting {cfg.mode} simulation ...")

        def job(log, progress, cancelled):
            return run(league, s, cfg, progress=progress, cancel=cancelled, log=log)

        self.worker = Worker(job, self)
        self.worker.log.connect(self.log.appendPlainText)
        self.worker.progress.connect(self.on_progress)
        self.worker.done.connect(self.done)
        self.worker.failed.connect(lambda tb: (self.log.appendPlainText(tb), error_box(self, "Simulation error", tb),
                                               self.busy(False)))
        self.busy(True)
        self.worker.start()

    def on_progress(self, a, b, msg):
        self.progress.setMaximum(max(b, 1))
        self.progress.setValue(a)
        self.progress.setFormat(f"{msg}  %p%")

    def busy(self, b):
        self.b_run.setEnabled(not b)
        self.b_cancel.setEnabled(b)

    def done(self, res):
        self.busy(False)
        self.log.appendPlainText(f"Finished in {res.elapsed:.1f} s" + (" (cancelled)" if res.cancelled else ""))
        if res.out_dir:
            self.log.appendPlainText(f"Logged to {res.out_dir}")
        self.app.results_ready.emit(res)
        if res.game and res.config.mode == "game" and res.config.replicates <= 1 and self.g_watch.isChecked():
            self.app.watch_game.emit(res.game)
