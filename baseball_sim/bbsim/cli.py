"""Command-line interface.

    python -m bbsim gui
    python -m bbsim download --season 2026 --stats 2026 2025 2024 --schedule 2027
    python -m bbsim build    --season 2026 --stats 2026 2025 2024 --schedule 2027   # -> leagues/mlb_2027.json.gz
    python -m bbsim season   --league mlb_2027.json.gz --reps 10 --workers 4
    python -m bbsim game     --league mlb_2027.json.gz --away LAD --home NYY
    python -m bbsim suite    --league mlb_2027.json.gz --suite suite.json --reps 5
    python -m bbsim synthetic                                                      # -> leagues/synthetic.json.gz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import paths


def _settings(args):
    from .engine.settings import SimSettings, preset
    s = preset(args.preset) if getattr(args, "preset", None) else SimSettings()
    if getattr(args, "settings", None):
        s = SimSettings.load(args.settings)
    for kv in getattr(args, "set", None) or []:
        k, v = kv.split("=", 1)
        cur = getattr(s, k)
        if isinstance(cur, bool):
            v = v.lower() in ("1", "true", "yes", "on")
        elif isinstance(cur, int):
            v = int(v)
        elif isinstance(cur, float):
            v = float(v)
        setattr(s, k, v)
    return s


def _league(path):
    """Load a league file: a path, or a name inside the data folder (bbsim_data/ or bbsim_data/leagues/)."""
    from .model.league import League
    for cand in (Path(path), paths.ROOT / path, paths.leagues_dir() / path):
        if cand.exists():
            return League.load(cand)
    raise SystemExit(f"league file not found: {path} (also looked in {paths.leagues_dir()})")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bbsim", description="Plate-appearance level MLB simulator")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("gui", help="launch the GUI")

    def data_args(p):
        p.add_argument("--season", type=int, default=2026, help="roster season (teams/venues)")
        p.add_argument("--stats", type=int, nargs="+", default=[2026, 2025, 2024], help="stat seasons")
        p.add_argument("--weights", type=float, nargs="+", default=None, help="season weights (newest first)")
        p.add_argument("--schedule", type=int, default=None, help="schedule season")
        p.add_argument("--historical-rosters", action="store_true", help="use end-of-season rosters, not current")

    p = sub.add_parser("download", help="download raw data")
    data_args(p)
    p.add_argument("--refresh", action="store_true")
    p = sub.add_parser("build", help="build a league file from downloaded data")
    data_args(p)
    p.add_argument("--out", default=None)
    p = sub.add_parser("synthetic", help="create a fictional league (no download needed)")
    p.add_argument("--teams", type=int, default=30)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=None)

    def sim_args(p):
        p.add_argument("--league", required=True)
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--preset", default=None)
        p.add_argument("--settings", default=None, help="settings JSON")
        p.add_argument("--set", nargs="*", help="override settings, e.g. pa_method=average park_effects=false")
        p.add_argument("--no-save", action="store_true")
    p = sub.add_parser("season", help="simulate seasons")
    sim_args(p)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--no-game-logs", action="store_true")
    p = sub.add_parser("game", help="simulate a single game (or N repeats)")
    sim_args(p)
    p.add_argument("--away", required=True)
    p.add_argument("--home", required=True)
    p.add_argument("--park", type=int, default=None)
    p.add_argument("--reps", type=int, default=1)
    p = sub.add_parser("suite", help="simulate a user-defined suite of games (JSON list of items)")
    sim_args(p)
    p.add_argument("--suite", required=True)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)

    if args.cmd in (None, "gui"):
        from .gui.app import main as gui_main
        return gui_main()
    if args.cmd == "download":
        from .data.sources import download_all
        r = download_all(args.season, args.stats, args.schedule, not args.historical_rosters, args.refresh)
        return 1 if r["errors"] else 0
    if args.cmd == "build":
        from .data.build import build_league
        lg = build_league(args.season, args.stats, args.weights, args.schedule, not args.historical_rosters)
        out = args.out or paths.leagues_dir() / f"mlb_{args.schedule or args.season}.json.gz"
        print("saved", lg.save(out))
        return 0
    if args.cmd == "synthetic":
        from .data.synthetic import synthetic_league
        lg = synthetic_league(args.teams, args.seed)
        out = args.out or paths.leagues_dir() / "synthetic.json.gz"
        print("saved", lg.save(out))
        return 0

    from .engine.runner import RunConfig, run
    from .engine.results import format_box, team_table, suite_table, league_summary
    lg = _league(args.league)
    s = _settings(args)

    def prog(k, n, msg):
        sys.stderr.write(f"\r{msg:<60}")
    if args.cmd == "season":
        cfg = RunConfig(mode="season", replicates=args.reps, seed=args.seed, workers=args.workers,
                        keep_game_logs=not args.no_game_logs, save=not args.no_save)
    elif args.cmd == "game":
        cfg = RunConfig(mode="game", replicates=args.reps, seed=args.seed, away=args.away, home=args.home,
                        park=args.park, save=not args.no_save)
    else:
        items = json.loads(Path(args.suite).read_text())
        cfg = RunConfig(mode="suite", replicates=args.reps, seed=args.seed, workers=args.workers, items=items,
                        save=not args.no_save)
    res = run(lg, s, cfg, progress=prog, log=lambda m: sys.stderr.write("\n" + m))
    sys.stderr.write("\n")
    if res.game is not None and args.cmd == "game" and args.reps <= 1:
        print(format_box(res.game, lg))
        print("\n".join(res.game["pbp"]))
    elif args.cmd == "season":
        print(team_table(res.reps, lg).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    else:
        print(suite_table(res.reps, lg).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in league_summary(res.reps, lg).items()},
                     indent=1))
    if res.out_dir:
        print("outputs:", res.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
