"""Main window."""
from __future__ import annotations

import sys

from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QMessageBox, QTabWidget

from .. import __version__, paths
from .common import AppState
from .calibration_tab import CalibrationTab
from .data_tab import DataTab
from .lab_tab import LabTab
from .parks_tab import ParksTab
from .players_tab import PlayersTab
from .results_tab import ResultsTab
from .roster_tab import RosterTab
from .settings_tab import SettingsTab
from .sim_tab import SimTab
from .teams_tab import TeamsTab


class MainWindow(QMainWindow):
    def __init__(self, app_state: AppState | None = None, autoload: bool = True):
        super().__init__()
        self.app = app_state or AppState()
        self.setWindowTitle(f"bbsim {__version__} - MLB at-bat simulator")
        self.resize(1400, 900)
        self.tabs = QTabWidget()
        self.data = DataTab(self.app)
        self.teams = TeamsTab(self.app)
        self.players = PlayersTab(self.app)
        self.roster = RosterTab(self.app)
        self.settings = SettingsTab(self.app)
        self.sim = SimTab(self.app)
        self.results = ResultsTab(self.app)
        self.lab = LabTab(self.app)
        self.parks = ParksTab(self.app)
        self.calibration = CalibrationTab(self.app)
        for w, name in ((self.data, "1. Data"), (self.teams, "2. Teams && lineups"), (self.players, "3. Players"),
                        (self.roster, "4. Roster editor"), (self.settings, "5. Assumptions"),
                        (self.sim, "6. Simulate"), (self.results, "7. Results"), (self.lab, "Matchup lab"),
                        (self.parks, "Stadiums"), (self.calibration, "Score calibration")):
            self.tabs.addTab(w, name)
        self.setCentralWidget(self.tabs)
        self.status = QLabel()
        self.statusBar().addPermanentWidget(self.status)
        self.app.league_changed.connect(self.update_status)
        self.app.roster_changed.connect(self.update_status)
        self.app.results_ready.connect(lambda _: self.tabs.setCurrentWidget(self.results))
        m = self.menuBar().addMenu("&File")
        for text, key, fn in (("Save league", QKeySequence.Save, self.data.save_dialog),
                              ("Load league...", QKeySequence.Open, self.data.load_dialog),
                              ("Quit", QKeySequence.Quit, self.close)):
            a = QAction(text, self)
            a.setShortcut(key)
            a.triggered.connect(fn)
            m.addAction(a)
        h = self.menuBar().addMenu("&Help")
        a = QAction("About the model", self)
        a.triggered.connect(self.about)
        h.addAction(a)
        self.update_status()
        if autoload:
            self.autoload()

    def autoload(self):
        files = sorted(paths.leagues_dir().glob("*.json*"), key=lambda p: -p.stat().st_mtime)
        if files:
            self.data.load_path(files[0])
        else:
            self.statusBar().showMessage("No league yet: use the Data tab to download MLB data, or create a "
                                         "synthetic league.", 15000)

    def update_status(self):
        lg = self.app.league
        if lg is None:
            self.status.setText("No league loaded")
            return
        dirty = " (unsaved roster changes)" if self.app.dirty else ""
        self.status.setText(f"League: {lg.name} - {len(lg.teams)} teams, {len(lg.players)} players, "
                            f"{len(lg.schedule)} scheduled games{dirty}")

    def about(self):
        QMessageBox.about(self, "About bbsim", ABOUT)

    def closeEvent(self, ev):
        if self.app.dirty and self.app.league is not None:
            r = QMessageBox.question(self, "Unsaved changes", "Save the league (rosters/parks) before quitting?",
                                     QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if r == QMessageBox.Cancel:
                ev.ignore()
                return
            if r == QMessageBox.Save:
                self.data.save_dialog()
        ev.accept()


ABOUT = """<h3>bbsim - plate-appearance-level baseball simulator</h3>
<p>Each plate appearance is resolved in three stages:</p>
<ol>
<li><b>PA outcome</b> (K / BB / HBP / HR / ball in play): the batter's and pitcher's regressed, platoon-split,
park-neutralised rates are combined with the selected method (odds ratio = generalised Log5 by default),
then adjusted for the park (by batter hand), times through the order and fatigue.</li>
<li><b>Batted ball</b>: type (GB/LD/FB/PU), direction (pull/centre/oppo) and hard contact come from the
batter's and pitcher's Statcast tendencies.</li>
<li><b>Defense</b>: the ball is assigned to a fielder; hit probability depends on type, direction, contact,
the batter's speed and the fielder's Outs Above Average; errors, extra bases, double plays, sac flies,
throws and baserunning follow.</li>
</ol>
<p>All choices are on the Assumptions tab. Data: MLB Stats API and Baseball Savant.</p>"""


def main(argv=None):
    qt = QApplication.instance() or QApplication(sys.argv if argv is None else argv)
    w = MainWindow()
    w.show()
    return qt.exec()


if __name__ == "__main__":
    sys.exit(main())
