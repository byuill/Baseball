"""Assumptions tab: every modelling choice, generated from SETTING_INFO."""
from __future__ import annotations

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout,
                               QGroupBox, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSpinBox, QVBoxLayout,
                               QWidget)

from .. import paths
from ..engine.settings import COMBINE_LABELS, PRESETS, SETTING_INFO, SimSettings, preset, GUI_RECOMMENDED
from .common import AppState

GROUP_HELP = {
    "Combination": "How a batter's and a pitcher's probability distributions are merged at each stage of a "
                   "plate appearance. Odds ratio (generalised Log5) treats each player's rate relative to the "
                   "league; averages treat them as equal-weight opinions.",
    "Talent": "How raw statistics become 'true talent' estimates (regression to the mean, uncertainty).",
    "Platoon": "Left/right handedness effects.",
    "Parks": "Stadium influences (Statcast park factors by batter handedness, turf).",
    "Balls in play": "Where batted balls go and whether the defense converts them into outs.",
    "Context": "Game-state effects on outcomes.",
    "Rules & manager": "How games are run: rules, pitching changes, steals, rest days.",
    "Score calibration": "Optional bounded action multipliers; train on earlier games and validate on later games.",
    "Logging": "What is recorded for every game.",
}


class SettingsTab(QWidget):
    def __init__(self, app: AppState):
        super().__init__()
        self.app = app
        self.widgets = {}
        top = QHBoxLayout()
        self.preset = QComboBox()
        self.preset.addItems(list(PRESETS))
        b_apply = QPushButton("Apply preset")
        b_apply.clicked.connect(self.apply_preset)
        b_reset = QPushButton("Reset defaults")
        b_reset.clicked.connect(app.use_gui_defaults)
        b_save = QPushButton("Save assumptions...")
        b_save.clicked.connect(self.save)
        b_load = QPushButton("Load assumptions...")
        b_load.clicked.connect(self.load)
        for w in (QLabel("Preset:"), self.preset, b_apply, b_reset, b_save, b_load):
            top.addWidget(w)
        top.addStretch()

        inner = QWidget()
        grid = QGridLayout(inner)
        groups = {}
        order = list(GROUP_HELP)
        for name, (label, group, kind, choices, help_) in SETTING_INFO.items():
            if group not in groups:
                box = QGroupBox(group)
                fl = QFormLayout(box)
                h = QLabel(GROUP_HELP.get(group, ""))
                h.setWordWrap(True)
                h.setStyleSheet("color: #555; font-size: 11px;")
                fl.addRow(h)
                groups[group] = (box, fl)
            box, fl = groups[group]
            if kind == "bool":
                w = QCheckBox()
                w.toggled.connect(self.changed)
            elif kind == "choice":
                w = QComboBox()
                for c in choices:
                    w.addItem(COMBINE_LABELS.get(c, c), c)
                w.currentIndexChanged.connect(self.changed)
            elif kind == "int":
                w = QSpinBox()
                w.setRange(int(choices[0]), int(choices[1]))
                w.valueChanged.connect(self.changed)
            else:
                w = QDoubleSpinBox()
                w.setRange(choices[0], choices[1])
                w.setSingleStep(choices[2])
                w.setDecimals(3)
                w.valueChanged.connect(self.changed)
            if help_:
                w.setToolTip(help_)
            fl.addRow(label, w)
            self.widgets[name] = (kind, w)
        for i, g in enumerate(order):
            if g in groups:
                grid.addWidget(groups[g][0], i // 2, i % 2)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(inner)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        v = QVBoxLayout(self)
        v.addLayout(top)
        v.addWidget(sc, 1)
        v.addWidget(self.summary)
        self._loading = False
        app.settings_changed.connect(self.sync_settings)
        self.sync_settings()

    def apply_preset(self):
        if self.preset.currentText() == GUI_RECOMMENDED:
            self.app.use_gui_defaults()
        else:
            self.load_settings(preset(self.preset.currentText()))

    def load_settings(self, s: SimSettings):
        self.app.set_settings(s)

    def sync_settings(self):
        s = self.app.settings
        self._loading = True
        d = s.to_dict()
        for name, (kind, w) in self.widgets.items():
            v = d.get(name)
            if kind == "bool":
                w.setChecked(bool(v))
            elif kind == "choice":
                i = w.findData(v)
                w.setCurrentIndex(max(i, 0))
            else:
                w.setValue(v)
        self._loading = False
        self.summary.setText(self.app.default_description)

    def current(self) -> SimSettings:
        d = self.app.settings.to_dict()
        for name, (kind, w) in self.widgets.items():
            if kind == "bool":
                d[name] = w.isChecked()
            elif kind == "choice":
                d[name] = w.currentData()
            elif kind == "int":
                d[name] = int(w.value())
            else:
                d[name] = float(w.value())
        return SimSettings.from_dict(d)

    def changed(self, *_):
        if self._loading:
            return
        s = self.current()
        self.app.set_settings(s)
        self.summary.setText(self.app.default_description)

    def save(self):
        fn, _ = QFileDialog.getSaveFileName(self, "Save assumptions", str(paths.presets_dir() / "assumptions.json"),
                                            "JSON (*.json)")
        if fn:
            self.current().save(fn)

    def load(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Load assumptions", str(paths.presets_dir()), "JSON (*.json)")
        if fn:
            self.load_settings(SimSettings.load(fn))
