"""QA/QC invariants of the game engine: box-score accounting, scoring rules and the structured event log."""
from collections import defaultdict

import pytest

from bbsim.data.synthetic import synthetic_league
from bbsim.engine.season import Simulator, simulate_game
from bbsim.engine.settings import SimSettings


@pytest.fixture(scope="module")
def lg():
    return synthetic_league(8, seed=21)


@pytest.fixture(scope="module")
def games(lg):
    teams = sorted(lg.teams)
    sim = Simulator(lg, SimSettings(), seed=4)
    out = []
    for i in range(400):
        a, h = teams[i % len(teams)], teams[(i * 3 + 1) % len(teams)]
        if a == h:
            h = teams[(teams.index(a) + 1) % len(teams)]
        out.append(sim.play(a, h, log_events=True))
    return out


def _tot(lines):
    t = defaultdict(int)
    for ln in lines.values():
        for k, v in ln.items():
            t[k] += v
    return t


def _walkoff(res):
    ln = res["line"]
    return res["home_runs"] > res["away_runs"] and ln["home"][-1] is not None and len(ln["home"]) >= 9


def test_box_score_accounting(games):
    for res in games:
        for side, opp in (("away", "home"), ("home", "away")):
            bat, pit = _tot(res["bat"][side]), _tot(res["pit"][opp])
            runs = res[f"{side}_runs"]
            assert sum(x for x in res["line"][side] if x is not None) == runs == bat["R"] == pit["R"]
            assert bat["H"] == pit["H"] == res[f"{side}_hits"] == bat["1B"] + bat["2B"] + bat["3B"] + bat["HR"]
            assert bat["PA"] == pit["BF"] == bat["AB"] + bat["BB"] + bat["HBP"] + bat["SF"]
            for k in ("BB", "K", "HR", "HBP"):
                assert bat[k] == pit[k]
            assert all(ln["ER"] <= ln["R"] for ln in res["pit"][opp].values())
            halves = sum(1 for x in res["line"][side] if x is not None)
            if side == "home" and _walkoff(res):
                assert 3 * (halves - 1) <= pit["OUTS"] < 3 * halves
            else:
                assert pit["OUTS"] == 3 * halves, (res["id"], side, pit["OUTS"], halves)
        dec = [sum(ln[k] for s in ("away", "home") for ln in res["pit"][s].values()) for k in ("W", "L")]
        assert dec == [1, 1]


def test_walkoff_only_winning_run_counts(games):
    """Except on a home run, a walk-off ends the game the moment the winning run scores."""
    seen = 0
    for res in games:
        if not _walkoff(res):
            continue
        last = [e for e in res["events"] if e["type"] in ("pa", "wp", "pb", "steal")][-1]
        if last.get("res") != "HR":
            seen += 1
            assert res["home_runs"] - res["away_runs"] == 1
            b = last["before"]["score"]
            assert b[1] <= b[0]  # home was not ahead before the final play
    assert seen > 0


def test_logging_does_not_change_the_game(lg):
    for seed in range(15):
        a = simulate_game(lg, SimSettings(), "T01", "T02", seed=seed, log_pbp=False, log_bb=False, log_events=False)
        b = simulate_game(lg, SimSettings(), "T01", "T02", seed=seed, log_pbp=True, log_bb=True, log_events=True)
        assert a["line"] == b["line"] and a["bat"] == b["bat"] and a["pit"] == b["pit"]


def test_event_log_is_consistent(games):
    for res in games:
        ev = res["events"]
        assert ev[0]["type"] == "half" and ev[-1]["type"] == "final"
        runs = [0, 0]
        for e in ev:
            side = 0 if e["top"] else 1
            runs[side] += len(e["scored"])
            assert e["after"]["score"] == runs, (res["id"], e)
            if e["type"] == "pa":
                assert e["res"] in ("K", "BB", "HBP", "HR", "1B", "2B", "3B", "E", "OUT", "DP", "FC", "SF")
                assert e["np"] >= 1 and e["after"]["outs"] >= e["before"]["outs"]
                if e["res"] not in ("K", "BB", "HBP"):
                    assert e["bb"] in ("GB", "LD", "FB", "PU") and e["pos"]
        assert runs == [res["away_runs"], res["home_runs"]]
        n_pa = sum(1 for e in ev if e["type"] == "pa")
        assert n_pa == sum(ln["PA"] for s in ("away", "home") for ln in res["bat"][s].values())


def test_unearned_runs_and_bullpen_usage(games):
    r = sum(ln["R"] for g in games for s in ("away", "home") for ln in g["pit"][s].values())
    er = sum(ln["ER"] for g in games for s in ("away", "home") for ln in g["pit"][s].values())
    assert 0.85 < er / r < 0.97
    pitchers = sum(len(g["pit"][s]) for g in games for s in ("away", "home")) / (2 * len(games))
    assert 3.6 < pitchers < 5.0
