"""Default filesystem locations (all overridable)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("BBSIM_HOME", Path(__file__).resolve().parent.parent / "bbsim_data"))


def raw_dir(season: int) -> Path:
    """Where raw downloads for one season are cached."""
    p = ROOT / "raw" / str(season)
    p.mkdir(parents=True, exist_ok=True)
    return p


def leagues_dir() -> Path:
    p = ROOT / "leagues"
    p.mkdir(parents=True, exist_ok=True)
    return p


def outputs_dir() -> Path:
    p = ROOT / "outputs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def presets_dir() -> Path:
    p = ROOT / "presets"
    p.mkdir(parents=True, exist_ok=True)
    return p
