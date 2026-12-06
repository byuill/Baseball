"""Data tab: download & preprocessing controls, league files."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QListWidget, QPlainTextEdit, QProgressBar, QPushButton,
                               QSpinBox, QVBoxLayout, QWidget)

from .. import paths
from ..data import sources
from .common import AppState, Worker, error_box, info_box

STEP_LABELS = {
    "teams": "Teams & divisions", "rosters": "Rosters (40-man / active)", "bios": "Player bios (bats/throws, age)",
    "batting": "Batting stats", "pitching": "Pitching stats", "fielding": "Fielding stats",
    "splits": "L/R platoon splits", "statcast": "Statcast batted-ball profiles",
    "sprint": "Sprint speed", "defense": "OAA, arm strength, catcher pop time",
    "parks": "Statcast park factors (All/L/R)", "venues": "Ballpark dimensions", "schedule": "Season schedule",
}


class DataTab(QWidget):
    def __init__(self, app: AppState):
        super().__init__()
        self.app = app
        self.worker = None
        this_year = dt.date.today().year
        last_complete = this_year if dt.date.today().month >= 10 else this_year - 1

        # ---------------------------------------------------------------- download options
        dl = QGroupBox("1. Download (MLB Stats API + Baseball Savant)")
        form = QFormLayout()
        self.roster_season = QSpinBox()
        self.roster_season.setRange(2015, this_year + 1)
        self.roster_season.setValue(last_complete)
        self.current = QCheckBox("Use current (today's) rosters")
        self.current.setChecked(True)
        form.addRow("Team / roster season", self._row(self.roster_season, self.current))
        self.stat_boxes = []
        stats_row = QHBoxLayout()
        for i, w in enumerate((5, 4, 3)):
            cb = QCheckBox(str(last_complete - i))
            cb.setChecked(True)
            sp = QDoubleSpinBox()
            sp.setRange(0, 10)
            sp.setValue(w)
            sp.setPrefix("weight ")
            stats_row.addWidget(cb)
            stats_row.addWidget(sp)
            self.stat_boxes.append((cb, sp, last_complete - i))
        stats_row.addStretch()
        sw = QWidget()
        sw.setLayout(stats_row)
        form.addRow("Statistics seasons (Marcel weights)", sw)
        self.sched_season = QSpinBox()
        self.sched_season.setRange(2015, this_year + 2)
        self.sched_season.setValue(last_complete + 1)
        form.addRow("Schedule season", self.sched_season)
        self.refresh = QCheckBox("Re-download files already in the cache")
        form.addRow("", self.refresh)
        steps = QGridLayout()
        self.step_boxes = {}
        for i, (k, lab) in enumerate(STEP_LABELS.items()):
            cb = QCheckBox(lab.replace("&", "&&"))
            cb.setChecked(True)
            self.step_boxes[k] = cb
            steps.addWidget(cb, i // 3, i % 3)
        stw = QWidget()
        stw.setLayout(steps)
        form.addRow("Data sets", stw)
        btns = QHBoxLayout()
        self.b_dl = QPushButton("Download")
        self.b_build = QPushButton("Build league from cache")
        self.b_both = QPushButton("Download + build")
        self.b_cancel = QPushButton("Cancel")
        self.b_cancel.setEnabled(False)
        for b in (self.b_dl, self.b_build, self.b_both, self.b_cancel):
            btns.addWidget(b)
        btns.addStretch()
        v = QVBoxLayout()
        v.addLayout(form)
        v.addLayout(btns)
        dl.setLayout(v)
        self.b_dl.clicked.connect(lambda: self.start(download=True, build=False))
        self.b_build.clicked.connect(lambda: self.start(download=False, build=True))
        self.b_both.clicked.connect(lambda: self.start(download=True, build=True))
        self.b_cancel.clicked.connect(self.cancel)

        # ---------------------------------------------------------------- league files
        lf = QGroupBox("2. League files")
        lv = QVBoxLayout()
        self.cur_label = QLabel("No league loaded.")
        self.cur_label.setWordWrap(True)
        lv.addWidget(self.cur_label)
        row = QHBoxLayout()
        b_load = QPushButton("Load league...")
        b_save = QPushButton("Save league as...")
        b_syn = QPushButton("New synthetic league")
        b_depth = QPushButton("Rebuild all depth charts")
        for b in (b_load, b_save, b_syn, b_depth):
            row.addWidget(b)
        row.addStretch()
        lv.addLayout(row)
        lv.addWidget(QLabel(f"Saved leagues in {paths.leagues_dir()} (double-click to load):"))
        self.files = QListWidget()
        self.files.itemDoubleClicked.connect(lambda it: self.load_path(paths.leagues_dir() / it.text()))
        lv.addWidget(self.files)
        lf.setLayout(lv)
        b_load.clicked.connect(self.load_dialog)
        b_save.clicked.connect(self.save_dialog)
        b_syn.clicked.connect(self.new_synthetic)
        b_depth.clicked.connect(self.rebuild_depth)

        # ---------------------------------------------------------------- log
        self.progress = QProgressBar()
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.status = QLabel()
        self.status.setWordWrap(True)

        lay = QGridLayout(self)
        lay.addWidget(dl, 0, 0)
        lay.addWidget(lf, 0, 1)
        lay.addWidget(self.status, 1, 0, 1, 2)
        lay.addWidget(self.progress, 2, 0, 1, 2)
        lay.addWidget(self.log, 3, 0, 1, 2)
        lay.setRowStretch(3, 1)
        app.league_changed.connect(self.refresh_label)
        app.roster_changed.connect(self.refresh_label)
        self.refresh_files()
        self.refresh_status()

    @staticmethod
    def _row(*ws):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        for x in ws:
            h.addWidget(x)
        h.addStretch()
        return w

    # ------------------------------------------------------------------ helpers
    def say(self, msg):
        self.log.appendPlainText(msg)

    def refresh_files(self):
        self.files.clear()
        for p in sorted(paths.leagues_dir().glob("*.json*"), key=lambda p: -p.stat().st_mtime):
            self.files.addItem(p.name)

    def refresh_status(self):
        s = self.roster_season.value()
        try:
            av = sources.raw_available(s)
            have = [k for k, v in av.items() if v]
            self.status.setText(f"Cache for {s}: {len(have)}/{len(av)} data sets present "
                                f"({', '.join(have) if have else 'none'}).  Data folder: {paths.ROOT}")
        except Exception as e:
            self.status.setText(str(e))

    def refresh_label(self):
        lg = self.app.league
        if lg is None:
            self.cur_label.setText("No league loaded.")
            return
        n_syn = sum(1 for p in lg.players.values() if p.synthetic)
        self.cur_label.setText(
            f"<b>{lg.name}</b><br>{len(lg.teams)} teams, {len(lg.players)} players ({n_syn} synthetic), "
            f"{len(lg.parks) - 1} parks, {len(lg.schedule)} scheduled games.<br>"
            f"File: {self.app.league_path or '(unsaved)'}{' - <i>modified</i>' if self.app.dirty else ''}")

    def _stats_seasons(self):
        out = [(s, sp.value()) for cb, sp, s in self.stat_boxes if cb.isChecked()]
        return [s for s, _ in out], [w for _, w in out]

    # ------------------------------------------------------------------ actions
    def start(self, download: bool, build: bool):
        seasons, weights = self._stats_seasons()
        if not seasons:
            error_box(self, "No seasons", "Select at least one statistics season.")
            return
        season = self.roster_season.value()
        sched = self.sched_season.value() if self.step_boxes["schedule"].isChecked() else None
        current = self.current.isChecked()
        steps = [k for k, cb in self.step_boxes.items() if cb.isChecked()]
        refresh = self.refresh.isChecked()

        def job(log, progress, cancelled):
            if download:
                r = sources.download_all(season, seasons, sched, current, refresh, steps, log=log,
                                         progress=lambda a, b: progress(a, b, "download"), cancelled=cancelled)
                if r["errors"]:
                    log(f"{len(r['errors'])} download errors (see above); building with what is available.")
            if build:
                from ..data.build import build_league
                log("Building league ...")
                lg = build_league(season, seasons, weights, sched, current, log=log)
                out = paths.leagues_dir() / f"mlb_{sched or season}_{'current' if current else season}.json.gz"
                lg.save(out)
                log(f"Saved {out}")
                return lg, out
            return None

        self._run(job)

    def _run(self, job):
        if self.worker and self.worker.isRunning():
            return
        self.worker = Worker(job, self)
        self.worker.log.connect(self.say)
        self.worker.progress.connect(lambda a, b, m: (self.progress.setMaximum(b), self.progress.setValue(a)))
        self.worker.done.connect(self.finished)
        self.worker.failed.connect(lambda tb: (self.say(tb), error_box(self, "Error", tb), self.set_busy(False)))
        self.set_busy(True)
        self.worker.start()

    def set_busy(self, busy):
        for b in (self.b_dl, self.b_build, self.b_both):
            b.setEnabled(not busy)
        self.b_cancel.setEnabled(busy)

    def cancel(self):
        if self.worker:
            self.worker.cancel()
            self.say("Cancelling ...")

    def finished(self, res):
        self.set_busy(False)
        self.refresh_status()
        self.refresh_files()
        if res:
            lg, out = res
            self.app.set_league(lg, out)
            self.say("League loaded.")

    def load_path(self, path):
        try:
            from ..model.league import League
            lg = League.load(path)
            self.app.set_league(lg, Path(path))
            self.say(f"Loaded {path}")
        except Exception as e:
            error_box(self, "Load failed", str(e))

    def load_dialog(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Load league", str(paths.leagues_dir()),
                                            "League files (*.json *.json.gz)")
        if fn:
            self.load_path(fn)

    def save_dialog(self):
        if self.app.league is None:
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Save league", str(paths.leagues_dir() / "my_league.json.gz"),
                                            "League files (*.json.gz *.json)")
        if fn:
            self.app.league.save(fn)
            self.app.league_path = Path(fn)
            self.app.dirty = False
            self.refresh_label()
            self.refresh_files()
            self.say(f"Saved {fn}")

    def new_synthetic(self):
        from ..data.synthetic import synthetic_league
        lg = synthetic_league(30, seed=dt.datetime.now().microsecond)
        self.app.set_league(lg, None)
        self.say("Created a synthetic 30-team league.")

    def rebuild_depth(self):
        if self.app.league is None:
            return
        from ..model.depth import build_all_depth
        build_all_depth(self.app.league)
        self.app.mark_roster_changed()
        info_box(self, "Depth charts", "All lineups, rotations and bullpens were rebuilt automatically.")
