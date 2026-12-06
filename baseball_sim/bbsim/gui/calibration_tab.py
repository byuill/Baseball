"""GUI for optional supervised action calibration (offline historical inputs)."""
from __future__ import annotations
import json
from pathlib import Path
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,
    QPushButton,QLineEdit,QSpinBox,QComboBox,QFileDialog,QPlainTextEdit,QProgressBar)
from ..engine.settings import gui_defaults
from ..engine.score_calibration import load_manifest, fit, apply_report
from .common import Worker,error_box,info_box

class CalibrationTab(QWidget):
    def __init__(self,app):
        super().__init__()
        self.app=app;self.worker=None;self.report=None
        v=QVBoxLayout(self)
        intro=QLabel("Learn bounded action weights from earlier MLB seasons, then test the locked candidate on a later season. "
            "This requires a historical calibration manifest with frozen preseason leagues, observed scores and action rates. "
            "Scores are never edited after play. See docs/SCORE_CALIBRATION.md. Full season searches can be computationally expensive.")
        intro.setWordWrap(True);v.addWidget(intro)
        f=QFormLayout();self.manifest=QLineEdit();self.manifest.setReadOnly(True)
        row=QHBoxLayout();row.addWidget(self.manifest);self.choose=QPushButton("Choose manifest...")
        self.choose.clicked.connect(self.pick);row.addWidget(self.choose);f.addRow("Historical data",row)
        self.candidates=QSpinBox();self.candidates.setRange(8,200);self.candidates.setValue(16)
        self.reps=QSpinBox();self.reps.setRange(2,50);self.reps.setValue(3)
        self.method=QComboBox();self.method.addItems(["Bayesian (local search)","Ridge (legacy)"])
        f.addRow("Optimizer",self.method)
        f.addRow("Candidates",self.candidates);f.addRow("Season replicates/candidate",self.reps);v.addLayout(f)
        h=QHBoxLayout()
        self.start_button=QPushButton("Train and validate");self.start_button.clicked.connect(self.start)
        self.cancel_button=QPushButton("Cancel");self.cancel_button.clicked.connect(self.cancel);self.cancel_button.setEnabled(False)
        self.save_button=QPushButton("Save report...");self.save_button.clicked.connect(self.save)
        self.load_button=QPushButton("Load report...");self.load_button.clicked.connect(self.load)
        self.apply_button=QPushButton("Apply validated weights");self.apply_button.clicked.connect(self.apply)
        for b in (self.start_button,self.cancel_button,self.save_button,self.load_button,self.apply_button):h.addWidget(b)
        v.addLayout(h);self.progress=QProgressBar();v.addWidget(self.progress)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);v.addWidget(self.log,1)
        self.busy(False)

    def pick(self):
        p,_=QFileDialog.getOpenFileName(self,"Calibration manifest","","JSON (*.json)")
        if p:self.manifest.setText(p)

    def busy(self,b):
        for w in (self.start_button,self.choose,self.load_button,self.candidates,self.reps,self.method):w.setEnabled(not b)
        self.cancel_button.setEnabled(b)
        self.save_button.setEnabled(not b and self.report is not None)
        self.apply_button.setEnabled(not b and bool(self.report and self.report.get("accepted")))

    def start(self):
        if self.worker and self.worker.isRunning():return
        path=self.manifest.text()
        if not path:
            error_box(self,"No manifest","Select historical calibration data first.");return
        candidates,reps=self.candidates.value(),self.reps.value()
        method="bayesian" if self.method.currentIndex()==0 else "ridge"
        self.report=None;self.log.clear()
        def job(log,progress,cancelled):
            try:
                train,valid=load_manifest(path)
                log(f"Training years: {[s.year for s in train]}; validation years: {[s.year for s in valid]}")
                return fit(train,valid,candidates=candidates,reps=reps,progress=progress,cancelled=cancelled,method=method)
            except InterruptedError:return None
        self.worker=Worker(job,self)
        self.worker.log.connect(self.log.appendPlainText)
        self.worker.progress.connect(self.on_progress)
        self.worker.done.connect(self.done)
        self.worker.failed.connect(self.failed)
        self.busy(True);self.worker.start()

    def on_progress(self,a,b,msg):
        self.progress.setMaximum(b);self.progress.setValue(a);self.log.appendPlainText(msg)

    def cancel(self):
        if self.worker:self.worker.cancel()

    def done(self,report):
        self.report=report;self.busy(False)
        if report is None:self.log.appendPlainText("Cancelled; no weights applied.");return
        self.show_report()

    def failed(self,msg):
        self.log.appendPlainText(msg);self.busy(False);error_box(self,"Calibration failed",msg)

    def show_report(self):
        r=self.report
        if r.get("format")!="bbsim-score-calibration-1":raise ValueError("Unknown calibration report")
        a,b=r["validation_baseline"]["mean"],r["validation_candidate"]["mean"]
        self.log.appendPlainText("Validation gate: "+("PASS" if r["accepted"] else "FAIL — baseline retained"))
        for k in ("crps","rmse","mae","run_bias","action_error"):
            self.log.appendPlainText(f"{k}: {a[k]:.4f} → {b[k]:.4f}")
        self.log.appendPlainText(json.dumps(r["weights"],indent=2))

    def save(self):
        if self.report is None:return
        p,_=QFileDialog.getSaveFileName(self,"Save calibration report","score_calibration.json","JSON (*.json)")
        if p:Path(p).write_text(json.dumps(self.report,indent=2,allow_nan=False))

    def load(self):
        p,_=QFileDialog.getOpenFileName(self,"Load calibration report","","JSON (*.json)")
        if not p:return
        try:
            self.report=json.loads(Path(p).read_text());self.show_report()
        except Exception as e:
            self.report=None;error_box(self,"Invalid report",str(e))
        self.busy(False)

    def apply(self):
        if self.app.league is None:
            error_box(self,"No league","Load a league compatible with the report first.");return
        try:
            base,_=gui_defaults(self.app.league)
            s=apply_report(base,self.report)
            self.app.set_settings(s)
            info_box(self,"Calibration applied","Validated weights applied to the recommended base configuration. "
                "Save assumptions to retain them, or Reset defaults to disable them.")
        except Exception as e:error_box(self,"Cannot apply weights",str(e))
