"""Roster editor: trades, signings, releases and synthetic players."""
from __future__ import annotations

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
                               QRadioButton, QScrollArea, QVBoxLayout, QWidget)

from ..data.synthetic import (BATTER_ARCHETYPES, BATTER_FIELDS, PITCHER_ARCHETYPES, PITCHER_FIELDS, batter_rates,
                              defaults, make_batter, make_pitcher, pitcher_rates)
from ..model.depth import build_depth
from .common import AppState, DataTable, info_box
from .player_view import PlayerDialog, player_rows

FA = "__FA__"
POSITIONS = ("C", "1B", "2B", "3B", "SS", "LF", "CF", "RF")


class TeamPanel(QWidget):
    def __init__(self, app: AppState, title: str):
        super().__init__()
        self.app = app
        self.combo = QComboBox()
        self.combo.currentIndexChanged.connect(self.refresh)
        self.search = QLineEdit()
        self.search.setPlaceholderText("filter (free agents) ...")
        self.search.returnPressed.connect(self.refresh)
        self.table = DataTable()
        self.table.doubleClicked.connect(self.open_player)
        v = QVBoxLayout(self)
        h = QHBoxLayout()
        h.addWidget(QLabel(title))
        h.addWidget(self.combo, 1)
        h.addWidget(self.search)
        v.addLayout(h)
        v.addWidget(self.table)

    def reload(self):
        lg = self.app.league
        cur = self.combo.currentData()
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem("Free agents / unrostered", FA)
        if lg:
            for abbr in sorted(lg.teams):
                self.combo.addItem(f"{abbr} - {lg.teams[abbr].name}", abbr)
        i = self.combo.findData(cur)
        self.combo.setCurrentIndex(i if i >= 0 else (1 if self.combo.count() > 1 else 0))
        self.combo.blockSignals(False)
        self.refresh()

    def team(self):
        return self.combo.currentData()

    def refresh(self):
        lg = self.app.league
        if lg is None:
            return
        abbr = self.team()
        if abbr == FA:
            txt = self.search.text().lower()
            ids = [p for p in lg.free_agents() if txt in lg.players[p].name.lower()]
            ids.sort(key=lambda p: -(lg.players[p].pa + lg.players[p].bf))
            ids = ids[:400]
            status = {p: "FA" for p in ids}
        else:
            t = lg.teams[abbr]
            ids = list(t.roster) + list(t.reserves)
            status = {p: ("active" if p in t.roster else "reserve") for p in ids}
        self.table.set_df(player_rows(lg, ids, status_of=status))

    def selected(self):
        return [int(x) for x in self.table.selected_values("pid")]

    def open_player(self):
        pid = self.table.current_value("pid")
        if pid is not None:
            PlayerDialog(self.app, int(pid), self).exec()


class RosterTab(QWidget):
    def __init__(self, app: AppState):
        super().__init__()
        self.app = app
        self.left, self.right = TeamPanel(app, "Team A"), TeamPanel(app, "Team B")
        mid = QVBoxLayout()
        buttons = [("Trade selected <->", self.trade), ("Move A -> B", lambda: self.move(self.left, self.right)),
                   ("Move B -> A", lambda: self.move(self.right, self.left)),
                   ("Release selected", self.release), ("Toggle active / reserve", self.toggle)]
        mid.addStretch()
        for lab, fn in buttons:
            b = QPushButton(lab)
            b.clicked.connect(fn)
            mid.addWidget(b)
        self.auto_depth = QCheckBox("Auto-rebuild depth charts\nof affected teams")
        self.auto_depth.setChecked(True)
        mid.addWidget(self.auto_depth)
        mid.addSpacing(20)
        b = QPushButton("Create synthetic player...")
        b.clicked.connect(lambda: self.synthetic(None))
        mid.addWidget(b)
        b = QPushButton("Clone / edit selected as\nsynthetic player...")
        b.clicked.connect(self.clone_selected)
        mid.addWidget(b)
        b = QPushButton("Delete selected synthetic")
        b.clicked.connect(self.delete_synthetic)
        mid.addWidget(b)
        mid.addStretch()
        lay = QHBoxLayout(self)
        lay.addWidget(self.left, 1)
        lay.addLayout(mid)
        lay.addWidget(self.right, 1)
        app.league_changed.connect(self.reload)
        app.roster_changed.connect(self.refresh)

    def reload(self):
        self.left.reload()
        self.right.reload()
        if self.right.combo.count() > 2:
            self.right.combo.setCurrentIndex(2)

    def refresh(self):
        self.left.refresh()
        self.right.refresh()

    def _after(self, teams):
        lg = self.app.league
        if self.auto_depth.isChecked():
            for abbr in teams:
                if abbr and abbr != FA and abbr in lg.teams:
                    build_depth(lg.teams[abbr], lg)
        self.app.mark_roster_changed()

    def trade(self):
        lg = self.app.league
        a, b = self.left.team(), self.right.team()
        ia, ib = self.left.selected(), self.right.selected()
        if not ia and not ib:
            info_box(self, "Trade", "Select players on one or both sides.")
            return
        if a == FA or b == FA:
            for pid in ia:
                lg.move_player(pid, None if b == FA else b)
            for pid in ib:
                lg.move_player(pid, None if a == FA else a)
        else:
            lg.trade(a, ia, b, ib)
        self._after([a, b])

    def move(self, src: TeamPanel, dst: TeamPanel):
        lg = self.app.league
        ids = src.selected()
        to = dst.team()
        for pid in ids:
            lg.move_player(pid, None if to == FA else to, active=True)
        self._after([src.team(), to])

    def release(self):
        lg = self.app.league
        for panel in (self.left, self.right):
            for pid in panel.selected():
                lg.move_player(pid, None)
        self._after([self.left.team(), self.right.team()])

    def toggle(self):
        lg = self.app.league
        for panel in (self.left, self.right):
            abbr = panel.team()
            if abbr == FA:
                continue
            t = lg.teams[abbr]
            for pid in panel.selected():
                active = pid in t.roster
                lg.move_player(pid, abbr, active=not active)
        self._after([self.left.team(), self.right.team()])

    def clone_selected(self):
        ids = self.left.selected() + self.right.selected()
        if not ids:
            info_box(self, "Clone", "Select a player to use as the template.")
            return
        self.synthetic(ids[0])

    def delete_synthetic(self):
        lg = self.app.league
        ids = [p for p in self.left.selected() + self.right.selected() if lg.players[p].synthetic]
        if not ids:
            info_box(self, "Delete", "Select one or more synthetic players.")
            return
        teams = {lg.team_of(p) for p in ids}
        for pid in ids:
            lg.remove_from_teams(pid)
            del lg.players[pid]
        self._after(list(teams))

    def synthetic(self, template_pid):
        lg = self.app.league
        if lg is None:
            return
        dlg = SyntheticDialog(self.app, template_pid, self.left.team(), self)
        if dlg.exec() == QDialog.Accepted:
            p, team, active, replace = dlg.result_player()
            if replace and template_pid in lg.players and lg.players[template_pid].synthetic:
                old_team = lg.team_of(template_pid)
                lg.remove_from_teams(template_pid)
                del lg.players[template_pid]
                p.id = template_pid
                team = team or old_team
            lg.add_player(p, None if team == FA else team, active)
            self._after([team])
            info_box(self, "Synthetic player", f"{p.name} added to {team if team != FA else 'free agents'}.")


class SyntheticDialog(QDialog):
    def __init__(self, app: AppState, template_pid=None, default_team=None, parent=None):
        super().__init__(parent)
        self.app = app
        lg = app.league
        self.template = lg.players.get(template_pid) if template_pid else None
        self.setWindowTitle("Synthetic player")
        self.resize(760, 760)
        outer = QVBoxLayout(self)
        top = QFormLayout()
        self.r_bat, self.r_pit = QRadioButton("Batter"), QRadioButton("Pitcher")
        h = QHBoxLayout()
        h.addWidget(self.r_bat)
        h.addWidget(self.r_pit)
        w = QWidget()
        w.setLayout(h)
        top.addRow("Type", w)
        self.name = QLineEdit("Synthetic Player")
        top.addRow("Name", self.name)
        self.arch = QComboBox()
        top.addRow("Archetype (fills rates)", self.arch)
        self.bats, self.throws = QComboBox(), QComboBox()
        self.bats.addItems(["R", "L", "S"])
        self.throws.addItems(["R", "L"])
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("Bats"))
        h2.addWidget(self.bats)
        h2.addWidget(QLabel("Throws"))
        h2.addWidget(self.throws)
        w2 = QWidget()
        w2.setLayout(h2)
        top.addRow("Handedness", w2)
        self.sample = QDoubleSpinBox()
        self.sample.setRange(10, 5000)
        self.sample.setValue(600)
        self.sample.setToolTip("Sample size behind the rates (PA or BF). Small samples are regressed more.")
        top.addRow("Sample size (PA / BF)", self.sample)
        self.starter = QCheckBox("Starting pitcher")
        self.starter.setChecked(True)
        top.addRow("", self.starter)
        self.team = QComboBox()
        self.team.addItem("Free agents", FA)
        for abbr in sorted(lg.teams):
            self.team.addItem(abbr, abbr)
        i = self.team.findData(default_team)
        if i >= 0:
            self.team.setCurrentIndex(i)
        self.active = QCheckBox("Active roster")
        self.active.setChecked(True)
        h3 = QHBoxLayout()
        h3.addWidget(self.team)
        h3.addWidget(self.active)
        w3 = QWidget()
        w3.setLayout(h3)
        top.addRow("Add to", w3)
        self.replace = QCheckBox("Replace the template player (only if it is synthetic)")
        top.addRow("", self.replace)
        outer.addLayout(top)

        self.rates_box = QGroupBox("Rates")
        self.rates_lay = QFormLayout()
        self.rates_box.setLayout(self.rates_lay)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        inner = QWidget()
        iv = QVBoxLayout(inner)
        iv.addWidget(self.rates_box)
        self.pos_box = QGroupBox("Positions (success-rate differential: +0.03 elite, -0.03 poor; arm mph)")
        pg = QGridLayout(self.pos_box)
        self.pos_w = {}
        for i, pos in enumerate(POSITIONS):
            cb = QCheckBox(pos)
            srd = QDoubleSpinBox()
            srd.setRange(-0.1, 0.1)
            srd.setSingleStep(0.005)
            srd.setDecimals(3)
            arm = QDoubleSpinBox()
            arm.setRange(60, 100)
            arm.setValue(85)
            pg.addWidget(cb, i, 0)
            pg.addWidget(QLabel("srd"), i, 1)
            pg.addWidget(srd, i, 2)
            pg.addWidget(QLabel("arm"), i, 3)
            pg.addWidget(arm, i, 4)
            self.pos_w[pos] = (cb, srd, arm)
        iv.addWidget(self.pos_box)
        sc.setWidget(inner)
        outer.addWidget(sc, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        outer.addWidget(bb)
        self.spins = {}
        self.r_bat.toggled.connect(self.rebuild_fields)
        self.arch.currentIndexChanged.connect(self.apply_archetype)
        is_pitcher = bool(self.template and self.template.pos == "P")
        (self.r_pit if is_pitcher else self.r_bat).setChecked(True)
        self.rebuild_fields()
        if self.template:
            t = self.template
            self.name.setText(t.name + (" (clone)" if not t.synthetic else ""))
            self.bats.setCurrentText(t.bats if t.bats in "RLS" else "R")
            self.throws.setCurrentText(t.throws if t.throws in "RL" else "R")
            rates = pitcher_rates(t) if is_pitcher else batter_rates(t)
            self.set_rates(rates)
            self.sample.setValue(max(t.bf if is_pitcher else t.pa, 50))
            for pos, (cb, srd, arm) in self.pos_w.items():
                f = t.fielding.get(pos)
                if f and f.get("inn", 0) > 20:
                    cb.setChecked(True)
                    srd.setValue(f.get("srd", 0.0))
                    if f.get("arm"):
                        arm.setValue(f["arm"])
            self.replace.setChecked(t.synthetic)
        else:
            self.replace.setEnabled(False)

    def rebuild_fields(self):
        while self.rates_lay.rowCount():
            self.rates_lay.removeRow(0)
        self.spins = {}
        batter = self.r_bat.isChecked()
        fields = BATTER_FIELDS if batter else PITCHER_FIELDS
        for k, (lab, d, lo, hi, step) in fields.items():
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            sp.setDecimals(3)
            sp.setValue(d)
            self.rates_lay.addRow(f"{lab} [{k}]", sp)
            self.spins[k] = sp
        self.arch.blockSignals(True)
        self.arch.clear()
        self.arch.addItems(list((BATTER_ARCHETYPES if batter else PITCHER_ARCHETYPES).keys()))
        self.arch.blockSignals(False)
        self.pos_box.setEnabled(batter)
        self.starter.setEnabled(not batter)
        self.sample.setValue(600 if batter else 700)

    def apply_archetype(self):
        batter = self.r_bat.isChecked()
        rates = defaults(BATTER_FIELDS if batter else PITCHER_FIELDS)
        rates.update((BATTER_ARCHETYPES if batter else PITCHER_ARCHETYPES).get(self.arch.currentText(), {}))
        self.set_rates(rates)
        if not batter:
            self.starter.setChecked("starter" in self.arch.currentText().lower())

    def set_rates(self, rates):
        for k, v in rates.items():
            if k in self.spins:
                self.spins[k].setValue(v)

    def result_player(self):
        lg = self.app.league
        pid = lg.next_synthetic_id()
        rates = {k: sp.value() for k, sp in self.spins.items()}
        if self.r_bat.isChecked():
            positions = {pos: {"srd": srd.value(), "arm": arm.value()} for pos, (cb, srd, arm) in self.pos_w.items()
                         if cb.isChecked()}
            p = make_batter(pid, self.name.text(), rates, self.sample.value(), self.bats.currentText(),
                            self.throws.currentText(), positions or {"DH": {}}, lg.lg)
            if not positions:
                p.pos = "DH"
                p.fielding = {}
        else:
            p = make_pitcher(pid, self.name.text(), rates, self.sample.value(), self.throws.currentText(),
                             self.starter.isChecked(), lg.lg, self.bats.currentText())
        return p, self.team.currentData(), self.active.isChecked(), self.replace.isChecked()
