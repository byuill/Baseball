"""Data tab: download & preprocessing controls, league files."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QListWidget, QPlainTextEdit, QProgressBar, QPushButton, QInputDialog,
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
    "minors": "Minor-league stats (AAA-A)",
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

        # ---------------------------------------------------------------- projections & minors
        from ..data.projections import FG_SYSTEMS
        pj = QGroupBox("3. Projections && minor leagues (applied to the loaded league)")
        pv = QVBoxLayout(pj)
        r1 = QHBoxLayout()
        self.fg_system = QComboBox()
        for k, lab in FG_SYSTEMS.items():
            self.fg_system.addItem(lab, k)
        b_fg = QPushButton("Download from FanGraphs")
        b_fg.setToolTip("Best effort: FanGraphs has no official API and may refuse automated requests. "
                        "Use 'Import projection files' with CSVs exported from fangraphs.com/projections otherwise.")
        b_imp = QPushButton("Import projection files...")
        b_clr = QPushButton("Clear projections")
        for w in (QLabel("System:"), self.fg_system, b_fg, b_imp, b_clr):
            r1.addWidget(w)
        r1.addStretch()
        pv.addLayout(r1)
        r2 = QHBoxLayout()
        self.add_missing = QCheckBox("Add projected players missing from the league as free agents, if projected for at least")
        self.min_new = QSpinBox()
        self.min_new.setRange(0, 700)
        self.min_new.setValue(50)
        self.min_new.setSuffix(" PA / BF")
        r2.addWidget(self.add_missing)
        r2.addWidget(self.min_new)
        r2.addStretch()
        pv.addLayout(r2)
        r3 = QHBoxLayout()
        b_min = QPushButton("Attach minor-league stats (download if needed)")
        r3.addWidget(b_min)
        self.b_forecast = QPushButton("Generate historical forecasts...")
        self.b_forecast.clicked.connect(self.generate_forecasts)
        r3.addWidget(self.b_forecast)
        r3.addStretch()
        pv.addLayout(r3)
        self.proj_label = QLabel()
        self.proj_label.setWordWrap(True)
        pv.addWidget(self.proj_label)
        b_fg.clicked.connect(self.fetch_projections)
        b_imp.clicked.connect(self.import_projections)
        b_clr.clicked.connect(self.clear_projections)
        b_min.clicked.connect(self.attach_minors)

        # ---------------------------------------------------------------- log
        self.progress = QProgressBar()
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.status = QLabel()
        self.status.setWordWrap(True)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(lf, 1)
        rv.addWidget(pj)
        lay = QGridLayout(self)
        lay.addWidget(dl, 0, 0)
        lay.addWidget(right, 0, 1)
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
            self.proj_label.setText("")
            return
        pm, mm = lg.meta.get("projections") or {}, lg.meta.get("minors")
        parts = [f"{'Batters' if k == 'bat' else 'Pitchers'}: {v['system']} ({v['matched']} matched"
                 f"{', ' + str(v['added']) + ' added' if v.get('added') else ''}, {v.get('imported', '')})"
                 for k, v in pm.items()]
        self.proj_label.setText(
            "Projections - " + ("; ".join(parts) if parts else ("historical forecasts generated" if lg.meta.get("historical_forecast") else "none imported")) + ".  Minor leagues - " +
            (f"{mm['players']} players with translated stats ({', '.join(map(str, mm['seasons']))})" if mm
             else "not attached") + ".  Use them via Assumptions > Talent source.")
        n_syn = sum(1 for p in lg.players.values() if p.synthetic)
        self.cur_label.setText(
            f"<b>{lg.name}</b><br>{len(lg.teams)} teams, {len(lg.players)} players ({n_syn} synthetic), "
            f"{len(lg.parks) - 1} parks, {len(lg.schedule)} scheduled games.<br>"
            f"File: {self.app.league_path or '(unsaved)'}{' - <i>modified</i>' if self.app.dirty else ''}")

    # ------------------------------------------------------------------ projections & minors
    def _league_job(self, fn, what):
        lg = self.app.league
        if lg is None:
            error_box(self, "No league", "Load or build a league first.")
            return

        def job(log, progress, cancelled):
            fn(lg, log)
            if self.add_missing.isChecked() and lg.meta.get("minors"):
                from ..data.minors import attach_minors
                sw = {int(k): v for k, v in (lg.meta.get("season_weights") or {}).items()}
                attach_minors(lg, sw, log=log)
            from ..model.depth import build_all_depth
            build_all_depth(lg, only_auto=True)
            log(f"{what} done; depth charts of auto-managed teams rebuilt. Save the league to keep the changes.")
            return ("modified", lg)
        self._run(job)

    def fetch_projections(self):
        from ..data import projections as pj
        system = self.fg_system.currentData()
        add, mn = self.add_missing.isChecked(), self.min_new.value()

        def fn(lg, log):
            for kind in ("bat", "pit"):
                try:
                    data = pj.fetch_fangraphs(system, kind, refresh=self.refresh.isChecked(), log=log)
                except (pj.FanGraphsBlocked, pj.ProjectionsUnavailable) as e:
                    log(str(e))
                    continue
                k, rows = pj.normalize_rows(data, kind)
                pj.apply_projections(lg, rows, k, system, add, log=log, min_new=mn)
        self._league_job(fn, "Projection download")

    def import_projections(self):
        from ..data import projections as pj
        files, _ = QFileDialog.getOpenFileNames(self, "Projection files (FanGraphs CSV export or JSON)",
                                                str(paths.ROOT), "Projections (*.csv *.json);;All files (*)")
        if not files:
            return
        system = self.fg_system.currentData()
        add, mn = self.add_missing.isChecked(), self.min_new.value()

        def fn(lg, log):
            for f in files:
                kind, rows = pj.load_projection_file(f)
                log(f"{Path(f).name}: {len(rows)} {'batter' if kind == 'bat' else 'pitcher'} rows")
                pj.apply_projections(lg, rows, kind, system, add, log=log, min_new=mn)
        self._league_job(fn, "Projection import")

    def clear_projections(self):
        from ..data.projections import clear_projections
        if self.app.league is not None:
            clear_projections(self.app.league)
            self.app.mark_roster_changed()
            self.say("Projections removed.")

    def attach_minors(self):
        from ..data.minors import attach_minors

        def fn(lg, log):
            sw = {int(k): v for k, v in (lg.meta.get("season_weights") or {}).items()}
            if not sw:
                s0 = (lg.season or dt.date.today().year) - 1
                sw = {s0: 1.0, s0 - 1: 0.8, s0 - 2: 0.6}
            attach_minors(lg, sw, log=log, download=True, refresh=self.refresh.isChecked())
        self._league_job(fn, "Minor-league translation")

    def generate_forecasts(self):
        lg = self.app.league
        if lg is None:
            error_box(self,"No league","Load a historical league first.")
            return
        if not lg.meta.get("stats_seasons") or any(p.synthetic for p in lg.players.values()):
            error_box(self,"Historical MLB league required","Use an MLB league with recorded historical stats seasons.")
            return
        latest = max(lg.meta["stats_seasons"])
        target, ok = QInputDialog.getInt(self,"Forecast target",
            "Target season (must follow the latest statistical input). If the existing schedule is for another year, it will be removed from the new league.",
            latest+1,latest+1,latest+1)
        if not ok:return
        from copy import deepcopy
        work = deepcopy(lg)
        if work.season != target:
            work.schedule = []
            work.meta["schedule_season"] = None
        work.season = target
        work.name = f"{target} historical forecast"
        def job(log,progress,cancelled):
            from ..data.forecast import attach_forecasts
            log(f"Calibrating historical player forecasts for {target}...")
            report = attach_forecasts(work,target)
            if cancelled():return None
            log(f"Forecasts generated: {report['bat']['players']} batting and {report['pit']['players']} pitching records. Save the new league.")
            return ("forecast",work,lg)
        self._run(job)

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
        for b in (self.b_dl, self.b_build, self.b_both, self.b_forecast):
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
        if res and res[0] == "forecast":
            _, work, source = res
            if self.app.league is not source:
                self.say("Forecast result discarded: another league was loaded while training.")
                return
            self.app.set_league(work,None)
            self.app.mark_roster_changed()
            self.say("Forecast league loaded; save it to retain the new forecasts.")
        elif res and res[0] == "modified":
            self.app.mark_roster_changed()
            self.refresh_label()
        elif res:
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
