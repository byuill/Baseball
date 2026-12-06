"""High-level run API used by the GUI and CLI (with optional multiprocessing)."""
from __future__ import annotations

import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Optional

from .. import paths
from ..model.league import League
from .results import save_outputs
from .season import simulate_season, simulate_suite, simulate_game
from .settings import SimSettings


@dataclass
class RunConfig:
    mode: str = "season"              # game | season | suite
    replicates: int = 1
    seed: Optional[int] = None
    workers: int = 1
    keep_game_logs: bool = True       # per-game player lines
    save: bool = True
    name: str = ""
    # single game
    away: str = ""
    home: str = ""
    park: Optional[int] = None
    away_sp: Optional[int] = None
    home_sp: Optional[int] = None
    # suite
    items: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


@dataclass
class RunResult:
    config: RunConfig
    reps: list
    out_dir: Optional[Path] = None
    elapsed: float = 0.0
    game: Optional[dict] = None       # single detailed game (mode=game, 1 replicate)
    cancelled: bool = False


def _worker(args):
    mode, league, sdict, seed, rep, extra = args
    s = SimSettings.from_dict(sdict)
    if mode == "season":
        return simulate_season(league, s, seed=seed, keep_lines=extra["keep"], rep=rep)
    return simulate_suite(league, s, extra["items"], seed=seed, keep_lines=extra["keep"], rep=rep,
                          keep_last=False)


def run(league: League, settings: SimSettings, cfg: RunConfig,
        progress: Optional[Callable[[int, int, str], None]] = None,
        cancel: Optional[Callable[[], bool]] = None,
        log: Optional[Callable[[str], None]] = None) -> RunResult:
    log = log or (lambda m: None)
    t0 = time.time()
    base_seed = cfg.seed if cfg.seed is not None else random.randrange(1 << 30)
    seeds = [base_seed + 7919 * i for i in range(max(cfg.replicates, 1))]
    reps, game = [], None
    cancelled = False

    if cfg.mode == "game" and cfg.replicates <= 1:
        res = simulate_game(league, settings, cfg.away, cfg.home, cfg.park, cfg.away_sp, cfg.home_sp,
                            seed=base_seed, log_pbp=True, log_bb=True)
        game = res
        from .season import summary_row, standings_from_games, _collect
        bat, pit, team_of, ferr = {}, {}, {}, {}
        from collections import defaultdict
        fe = defaultdict(int)
        lines = {"bat": [], "pit": []}
        _collect(res, bat, pit, team_of, fe, lines, 0, 1)
        games = [summary_row(res, {"rep": 0, "game": 1, "item": 1, "label": f"{cfg.away} @ {cfg.home}"})]
        reps = [{"mode": "suite", "rep": 0, "seed": base_seed, "games": games, "bat": bat, "pit": pit,
                 "team_of": team_of, "fld_err": dict(fe), "standings": standings_from_games(games, league),
                 "flags": {}, "lines": lines, "pbp": [(res["id"], res["away"], res["home"], res["pbp"])],
                 "batted_balls": res["batted_balls"]}]
        if progress:
            progress(1, 1, "game")
    else:
        mode = cfg.mode
        items = cfg.items
        if mode == "game":  # same matchup repeated N times
            mode = "suite"
            items = [{"away": cfg.away, "home": cfg.home, "park": cfg.park, "games": cfg.replicates,
                      "away_sp": cfg.away_sp, "home_sp": cfg.home_sp, "label": f"{cfg.away} @ {cfg.home}"}]
            seeds = [base_seed]
        n = len(seeds)
        extra = {"keep": cfg.keep_game_logs, "items": items}
        if cfg.workers > 1 and n > 1:
            log(f"Running {n} replicates on {cfg.workers} processes ...")
            ctx = mp.get_context("spawn")
            sd = settings.to_dict()
            with ProcessPoolExecutor(max_workers=cfg.workers, mp_context=ctx) as ex:
                futs = [ex.submit(_worker, (mode, league, sd, sd_, i, extra)) for i, sd_ in enumerate(seeds)]
                done = 0
                for f in as_completed(futs):
                    if cancel and cancel():
                        cancelled = True
                        for g in futs:
                            g.cancel()
                        break
                    reps.append(f.result())
                    done += 1
                    if progress:
                        progress(done, n, f"replicate {done}/{n}")
            reps.sort(key=lambda r: r["rep"])
        else:
            for i, sd_ in enumerate(seeds):
                if cancel and cancel():
                    cancelled = True
                    break

                def prog(k, tot, i=i):
                    if progress:
                        progress(i * tot + k, n * tot, f"replicate {i + 1}/{n}: game {k}/{tot}")
                if mode == "season":
                    r = simulate_season(league, settings, seed=sd_, keep_lines=cfg.keep_game_logs, progress=prog,
                                        cancel=cancel, rep=i)
                else:
                    r = simulate_suite(league, settings, items, seed=sd_, keep_lines=cfg.keep_game_logs,
                                       progress=prog, cancel=cancel, rep=i, keep_last=(n == 1))
                    if n == 1 and r.get("last_game"):
                        game = r["last_game"]
                reps.append(r)
                log(f"Replicate {i + 1}/{n} done ({len(r['games'])} games)")
    out_dir = None
    if cfg.save and reps:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = cfg.name or cfg.mode
        out_dir = paths.outputs_dir() / f"{stamp}_{name}"
        save_outputs(out_dir, reps, league, settings, {**cfg.to_dict(), "base_seed": base_seed})
        if game is not None and game.get("events"):
            import json
            # the full single game, including its event log: `python -m bbsim replay <folder>/game.json`
            (out_dir / "game.json").write_text(json.dumps(game, default=str))
        log(f"Results written to {out_dir}")
    return RunResult(cfg, reps, out_dir, time.time() - t0, game, cancelled)
