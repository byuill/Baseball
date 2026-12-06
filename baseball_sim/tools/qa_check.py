"""QA/QC check: box-score accounting invariants for every game, plus league distributions vs real MLB.

    python tools/qa_check.py --league mlb_2027.json.gz --seasons 2

Runs full seasons (the league's schedule) and prints every invariant violation (there should be none),
then the simulated league's distributions next to typical MLB values.
"""
import argparse
import os
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bbsim.cli import _league  # noqa: E402
from bbsim.engine.season import Simulator, TeamState, day_number  # noqa: E402
from bbsim.engine.settings import SimSettings  # noqa: E402


def check(res, errs, s):
    gid = res["id"]
    ln = res["line"]
    for side, opp in (("away", "home"), ("home", "away")):
        runs = res[f"{side}_runs"]
        line = [x for x in ln[side] if x is not None]
        bat = res["bat"][side]
        pit_opp = res["pit"][opp]
        tb = defaultdict(int)
        for l in bat.values():
            for k, v in l.items():
                tb[k] += v
            if l["PA"] != l["AB"] + l["BB"] + l["HBP"] + l["SF"]:
                errs.append((gid, side, "PA!=AB+BB+HBP+SF", l))
            if l["H"] != l["1B"] + l["2B"] + l["3B"] + l["HR"]:
                errs.append((gid, side, "H!=sum", l))
        tp = defaultdict(int)
        for pid, l in pit_opp.items():
            for k, v in l.items():
                tp[k] += v
            if l["ER"] > l["R"]:
                errs.append((gid, opp, "ER>R", pid, l))
        if sum(line) != runs or tb["R"] != runs or tp["R"] != runs:
            errs.append((gid, side, "runs", runs, sum(line), tb["R"], tp["R"]))
        if tb["H"] != res[f"{side}_hits"] or tp["H"] != tb["H"]:
            errs.append((gid, side, "hits", tb["H"], tp["H"], res[f"{side}_hits"]))
        for k in ("BB", "HBP", "K", "HR"):
            if tb[k] != tp[k]:
                errs.append((gid, side, k, tb[k], tp[k]))
        if tb["PA"] != tp["BF"]:
            errs.append((gid, side, "PA!=BF", tb["PA"], tp["BF"]))
        if tb["RBI"] > runs:
            errs.append((gid, side, "RBI>R", tb["RBI"], runs))
        halves = len(line)
        walkoff = side == "home" and res["home_runs"] > res["away_runs"] and halves >= 9 \
            and len(ln["home"]) == len(ln["away"]) and ln["home"][-1] is not None
        if walkoff:
            if not (3 * (halves - 1) <= tp["OUTS"] <= 3 * halves - 1):
                errs.append((gid, side, "outs(walkoff)", tp["OUTS"], halves))
        elif tp["OUTS"] != 3 * halves:
            errs.append((gid, side, "outs", tp["OUTS"], halves, ln))
        # walk-off margin rule (non-HR): winning margin must be 1 unless last play was a HR (can't see; record)
    if not res["tie"]:
        for side in ("away", "home"):
            pit = res["pit"][side]
            w = sum(l["W"] for l in pit.values())
            l_ = sum(l["L"] for l in pit.values())
            sv = sum(l["SV"] for l in pit.values())
            won = res["winner"] == res[side]
            if (w, l_) != ((1, 0) if won else (0, 1)):
                errs.append((gid, side, "W/L", w, l_))
            if sv > (1 if won else 0):
                errs.append((gid, side, "SV", sv))
            if sum(l["GS"] for l in pit.values()) != 1:
                errs.append((gid, side, "GS"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", required=True, help="league file (path or name in bbsim_data/leagues)")
    ap.add_argument("--seasons", type=int, default=2)
    args = ap.parse_args()
    lg = _league(args.league)
    if not lg.schedule:
        import random
        from bbsim.engine.season import generate_schedule
        lg.schedule = generate_schedule(lg, random.Random(1))
    s = SimSettings()
    reps = args.seasons
    errs = []
    G = []
    T, P = defaultdict(float), defaultdict(float)
    sp_outs, sp_np, cg = [], [], 0
    walkoff_margin = Counter()
    t0 = time.time()
    for rep in range(reps):
        sim = Simulator(lg, s, seed=100 + rep)
        states = {a: TeamState() for a in lg.teams}
        for i, g in enumerate(lg.schedule):
            day = day_number(g.get("date", "")) or i
            res = sim.play(g["away"], g["home"], g.get("park"), day, g.get("date", ""), states, rest=True,
                           game_id=f"{rep}-{i}")
            check(res, errs, s)
            G.append(res)
            for side in ("away", "home"):
                for l in res["bat"][side].values():
                    for k, v in l.items():
                        T[k] += v
                for l in res["pit"][side].values():
                    for k, v in l.items():
                        P[k] += v
                    if l["GS"]:
                        sp_outs.append(l["OUTS"])
                        sp_np.append(l["NP"])
                        if l["OUTS"] >= 27 and len(res["pit"][side]) == 1:
                            cg += 1
            if res["home_runs"] > res["away_runs"] and res["line"]["home"][-1] is not None:
                walkoff_margin[res["home_runs"] - res["away_runs"]] += 1
    el = time.time() - t0
    n = len(G)
    tg = 2 * n
    print(f"{n} games in {el:.1f}s; invariant violations: {len(errs)}")
    for e in errs[:15]:
        print("  ", e)
    print(Counter(e[2] for e in errs))
    runs = [g["away_runs"] for g in G] + [g["home_runs"] for g in G]
    import statistics as st
    print(f"R/team-game {st.mean(runs):.2f} sd {st.pstdev(runs):.2f}  (MLB ~4.4-4.5, sd ~3.1)")
    print(f"shutouts/team-game {sum(r == 0 for r in runs) / tg:.3f} (MLB ~.065)  10+ runs {sum(r >= 10 for r in runs) / tg:.3f} (~.07)")
    print(f"extra-inning games {sum(g['innings'] > 9 for g in G) / n:.3f} (MLB ~.085)  1-run games "
          f"{sum(abs(g['home_runs'] - g['away_runs']) == 1 for g in G) / n:.3f} (~.28)  ties {sum(g['tie'] for g in G)}")
    print(f"home win {sum(g['winner'] == g['home'] for g in G) / n:.3f} (~.53)  walk-off margins {dict(walkoff_margin)}")
    print(f"SP IP/start {st.mean(sp_outs) / 3:.2f} (MLB ~5.2)  SP NP {st.mean(sp_np):.1f} (~87)  CG {cg / tg:.4f} (~.003)")
    print(f"pitchers/team-game {P['G'] / tg:.2f} (~4.4)  NP/team-game {P['NP'] / tg:.1f} (~146)")
    print(f"SB {T['SB'] / tg:.2f} (~.75) CS {T['CS'] / tg:.2f} (~.18)  E {sum(g['away_err'] + g['home_err'] for g in G) / tg:.2f} (~.55)")
    print(f"LOB {sum(g['away_lob'] + g['home_lob'] for g in G) / tg:.2f} (~6.8)  GIDP {T['GIDP'] / tg:.2f} (~.70)  "
          f"SF {T['SF'] / tg:.2f} (~.24)  WP {P['WP'] / tg:.2f} (~.33)")
    print(f"SV/game {P['SV'] / n:.2f} (~.50) HLD/game {P['HLD'] / n:.2f} (~.95) BS/game {P['BS'] / n:.2f} (~.24)")
    print(f"ER/R {P['ER'] / P['R']:.3f} (~.92)   K% {T['K'] / T['PA']:.3f} BB% {T['BB'] / T['PA']:.3f} HR% {T['HR'] / T['PA']:.4f}")
    ab = T["AB"]
    print(f"AVG {T['H'] / ab:.3f} OBP {(T['H'] + T['BB'] + T['HBP']) / (ab + T['BB'] + T['HBP'] + T['SF']):.3f} "
          f"SLG {(T['H'] + T['2B'] + 2 * T['3B'] + 3 * T['HR']) / ab:.3f}  3B/team-game {T['3B'] / tg:.3f} (~.13)")
    L = {"runs_pa": float("nan"), "babip": float("nan"), "x2b": float("nan"), "x3b": float("nan"),
         "gidp_pa": float("nan"), "sf_pa": float("nan"), "np_pa": float("nan"), **lg.lg}
    nh = T['H'] - T['HR']
    print(f"R/PA {T['R'] / T['PA']:.4f} (real {L['runs_pa']:.4f})  BABIP {nh / (ab - T['K'] - T['HR'] + T['SF']):.4f} (real {L['babip']:.4f})"
          f"  2B share {T['2B'] / nh:.4f} ({L['x2b']:.4f}) 3B share {T['3B'] / nh:.4f} ({L['x3b']:.4f})"
          f"  GIDP/PA {T['GIDP'] / T['PA']:.4f} ({L['gidp_pa']:.4f}) SF/PA {T['SF'] / T['PA']:.4f} ({L['sf_pa']:.4f})"
          f"  SB+CS/PA {(T['SB'] + T['CS']) / T['PA']:.4f}  NP/PA {P['NP'] / P['BF']:.2f} ({L['np_pa']:.2f})")
    # reproducibility: same seed, logging on vs off
    t1, t2 = sorted(lg.teams)[:2]
    a = Simulator(lg, s, seed=5).play(t1, t2, log_pbp=False, log_bb=False)
    b = Simulator(lg, s, seed=5).play(t1, t2, log_pbp=True, log_bb=True, log_events=True)
    print("same seed log on/off identical:", (a["away_runs"], a["home_runs"], a["line"]) == (b["away_runs"], b["home_runs"], b["line"]))


if __name__ == "__main__":
    main()
