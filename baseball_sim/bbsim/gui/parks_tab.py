"""Stadiums tab: Statcast park factors, dimensions, and custom ballparks."""
from __future__ import annotations

import copy

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel,
                               QLineEdit, QMessageBox, QPushButton, QSpinBox, QSplitter, QVBoxLayout, QWidget)

from ..model.park import NEUTRAL_PARK_ID, PF_KEYS, Park
from .common import AppState, DataTable
from .plots import Canvas, draw_field

PF_LABEL = {"hr": "HR", "1b": "1B", "2b": "2B", "3b": "3B", "so": "K", "bb": "BB", "bacon": "BACON",
            "hits": "Hits", "runs": "Runs"}
DIMS = (("leftLine", "LF line"), ("leftCenter", "LCF"), ("center", "CF"), ("rightCenter", "RCF"),
        ("rightLine", "RF line"))


class ParksTab(QWidget):
    def __init__(self, app: AppState):
        super().__init__()
        self.app = app
        top = QHBoxLayout()
        self.side = QComboBox()
        self.side.addItem("All batters", "All")
        self.side.addItem("Left-handed batters", "L")
        self.side.addItem("Right-handed batters", "R")
        self.side.currentIndexChanged.connect(self.refresh)
        top.addWidget(QLabel("Park factors for:"))
        top.addWidget(self.side)
        top.addWidget(QLabel("  (100 = average; Statcast 3-year rolling; used when 'Park effects' is on)"))
        top.addStretch()
        self.table = DataTable()
        self.table.clicked.connect(self.select)

        # editor
        ed = QGroupBox("Selected park")
        ev = QVBoxLayout(ed)
        self.canvas = Canvas(4, 3.6)
        ev.addWidget(self.canvas, 1)
        form = QFormLayout()
        self.name = QLineEdit()
        form.addRow("Name", self.name)
        self.roof = QComboBox()
        self.roof.addItems(["Open", "Retractable", "Dome"])
        self.turf = QComboBox()
        self.turf.addItems(["Grass", "Artificial Turf"])
        form.addRow("Roof", self.roof)
        form.addRow("Surface", self.turf)
        ev.addLayout(form)
        g = QGridLayout()
        g.addWidget(QLabel("factor"), 0, 0)
        for j, s in enumerate(("All", "L", "R")):
            g.addWidget(QLabel(f"<b>{s}</b>"), 0, j + 1)
        self.spins = {}
        for i, k in enumerate(PF_KEYS):
            g.addWidget(QLabel(PF_LABEL[k]), i + 1, 0)
            for j, s in enumerate(("All", "L", "R")):
                sp = QSpinBox()
                sp.setRange(40, 200)
                self.spins[(s, k)] = sp
                g.addWidget(sp, i + 1, j + 1)
        ev.addLayout(g)
        dg = QHBoxLayout()
        self.dims = {}
        for key, lab in DIMS:
            sp = QSpinBox()
            sp.setRange(250, 500)
            sp.setSuffix(" ft")
            sp.setToolTip(lab)
            self.dims[key] = sp
            dg.addWidget(QLabel(lab))
            dg.addWidget(sp)
        ev.addLayout(dg)
        h = QHBoxLayout()
        for lab, fn in (("Save changes", self.save), ("New custom park (copy)", self.new_park),
                        ("Delete custom park", self.delete), ("Set as home park of...", self.assign)):
            b = QPushButton(lab)
            b.clicked.connect(fn)
            h.addWidget(b)
        ev.addLayout(h)
        self.status = QLabel()
        self.status.setWordWrap(True)
        ev.addWidget(self.status)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.table)
        split.addWidget(ed)
        split.setSizes([760, 480])
        v = QVBoxLayout(self)
        v.addLayout(top)
        v.addWidget(split, 1)
        self.current = None
        app.league_changed.connect(self.refresh)

    def refresh(self):
        lg = self.app.league
        if lg is None:
            return
        side = self.side.currentData()
        rows = []
        for pid, p in lg.parks.items():
            f = p.factors.get(side) or p.factors.get("All") or {}
            row = {"pid": pid, "Park": p.name, "Team": p.team or ("custom" if p.custom else ""),
                   **{PF_LABEL[k]: f.get(k, 100.0) for k in PF_KEYS},
                   "Roof": p.roof, "Surface": p.turf, "Elev ft": p.elevation or 0}
            for key, lab in DIMS:
                row[lab] = (p.dims or {}).get(key)
            rows.append(row)
        df = pd.DataFrame(rows).sort_values("Runs", ascending=False)
        self.table.set_df(df)
        if self.current is None or self.current not in lg.parks:
            self.current = df.iloc[0]["pid"] if len(df) else None
        self.show_park()

    def select(self, *_):
        pid = self.table.current_value("pid")
        if pid is not None:
            self.current = int(pid)
            self.show_park()

    def park(self) -> Park | None:
        lg = self.app.league
        return lg.parks.get(self.current) if lg and self.current is not None else None

    def show_park(self):
        p = self.park()
        if p is None:
            return
        self.name.setText(p.name)
        self.roof.setCurrentText(p.roof if p.roof in ("Open", "Retractable", "Dome") else "Open")
        self.turf.setCurrentIndex(1 if "rtificial" in (p.turf or "") else 0)
        for (s, k), sp in self.spins.items():
            f = p.factors.get(s) or p.factors.get("All") or {}
            sp.setValue(int(round(f.get(k, 100.0))))
        for key, sp in self.dims.items():
            sp.setValue(int((p.dims or {}).get(key) or {"leftLine": 330, "rightLine": 330, "center": 400}.get(key, 375)))
        self.canvas.clear()
        ax = self.canvas.fig.add_subplot(111)
        f = p.factors.get("All", {})
        draw_field(ax, p, f"{p.name}\nHR {f.get('hr', 100):.0f}  Runs {f.get('runs', 100):.0f}  "
                          f"2B {f.get('2b', 100):.0f}  3B {f.get('3b', 100):.0f}")
        self.canvas.draw()
        users = [a for a, t in self.app.league.teams.items() if t.venue_id == p.id]
        self.status.setText(f"Park id {p.id}; home of: {', '.join(users) or 'nobody'}; source: {p.source or '-'}")

    def save(self):
        p = self.park()
        if p is None:
            return
        p.name = self.name.text().strip() or p.name
        p.roof = self.roof.currentText()
        p.turf = self.turf.currentText()
        for (s, k), sp in self.spins.items():
            p.factors.setdefault(s, {})[k] = float(sp.value())
        p.dims = {key: sp.value() for key, sp in self.dims.items()}
        if not p.custom:
            p.source = (p.source + " (edited)") if "edited" not in (p.source or "") else p.source
        self.app.mark_roster_changed()
        self.refresh()

    def new_park(self):
        lg = self.app.league
        p = self.park()
        if lg is None or p is None:
            return
        name, ok = QInputDialog.getText(self, "New park", "Name of the custom park:", text=f"{p.name} (custom)")
        if not ok or not name.strip():
            return
        nid = min([NEUTRAL_PARK_ID] + list(lg.parks)) - 1
        q = Park.from_dict(copy.deepcopy(p.to_dict()))
        q.id, q.name, q.team, q.custom, q.source = nid, name.strip(), None, True, f"copy of {p.name}"
        lg.parks[nid] = q
        self.current = nid
        self.app.mark_roster_changed()
        self.refresh()

    def delete(self):
        lg = self.app.league
        p = self.park()
        if p is None or not p.custom:
            QMessageBox.information(self, "Delete", "Only custom parks can be deleted.")
            return
        for t in lg.teams.values():
            if t.venue_id == p.id:
                QMessageBox.warning(self, "Delete", f"{t.abbr} plays home games there; reassign it first.")
                return
        del lg.parks[p.id]
        self.current = None
        self.app.mark_roster_changed()
        self.refresh()

    def assign(self):
        lg = self.app.league
        p = self.park()
        if p is None:
            return
        team, ok = QInputDialog.getItem(self, "Home park", f"Make {p.name} the home park of:", sorted(lg.teams), 0,
                                        False)
        if ok and team:
            lg.teams[team].venue_id = p.id
            self.app.mark_roster_changed()
            self.show_park()
