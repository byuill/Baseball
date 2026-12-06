"""Historical starting lineups and available staff from MLB game box scores.

Only deployment metadata is used: no game score, batting line, pitch count or
actual relief order enters the simulation. This is conditional retrospective
replay, not a forecast of injuries, trades or managerial decisions.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from .http import cached_json
from .sources import MLB
from .. import paths
from ..model.constants import LINEUP_POS


def parse_side(side):
    players = side.get("players", {})
    slots = {}
    for row in players.values():
        try:
            order = int(row.get("battingOrder", 0))
            pid = int(row["person"]["id"])
        except (KeyError, ValueError, TypeError):
            continue
        if order not in range(100, 901, 100):
            continue
        positions = row.get("allPositions") or [row.get("position", {})]
        pos = positions[0].get("abbreviation")
        if order in slots:
            raise ValueError("duplicate starting batting slot")
        slots[order] = (pid, pos)
    if sorted(slots) != list(range(100, 901, 100)):
        raise ValueError("incomplete starting lineup")
    lineup = [slots[k] for k in sorted(slots)]
    pitchers = side.get("pitchers") or []
    if not pitchers:
        raise ValueError("missing starting pitcher")
    starter = int(pitchers[0])
    # A two-way starting pitcher can also be the DH.
    lineup = [(pid, "DH" if pid == starter and pos == "P" else pos) for pid,pos in lineup]
    if set(pos for _,pos in lineup) != set(LINEUP_POS) or len({pid for pid,_ in lineup}) != 9:
        raise ValueError("invalid starting positions")
    # Boxscore includes the listed bullpen and players who pitched. The union
    # avoids excluding relievers who entered, but is not an official active roster.
    pool = set(int(pid) for pid in side.get("bullpen", []))
    pool.update(int(pid) for pid in pitchers[1:])
    # Some historical feeds omit the bullpen list. Only then use the listed staff.
    for row in players.values() if not side.get("bullpen") else []:
        positions = row.get("allPositions") or [row.get("position", {})]
        if any(p.get("abbreviation") == "P" for p in positions) and row.get("person", {}).get("id"):
            pool.add(int(row["person"]["id"]))
    pool.update(int(pid) for pid in pitchers)
    pool.difference_update({starter, *(pid for pid,_ in lineup)})
    if not pool:
        raise ValueError("empty pitching pool")
    return {"lineup": lineup, "starter": starter, "bullpen": sorted(pool)}


def parse_boxscore(raw):
    return {side: parse_side(raw["teams"][side]) for side in ("away", "home")}


def validate_deployment(deployment, league):
    for side in ("away", "home"):
        d = deployment[side]
        lu = d["lineup"]
        ids = [pid for pid,_ in lu]
        if len(ids) != 9 or len(set(ids)) != 9 or set(pos for _,pos in lu) != set(LINEUP_POS):
            raise ValueError("invalid lineup")
        if not d["bullpen"] or d["starter"] in d["bullpen"]:
            raise ValueError("invalid bullpen")
        if any(pid not in league.players for pid in ids + [d["starter"]] + list(d["bullpen"])):
            raise ValueError("deployment player absent from ratings database")


def attach_deployments(league, schedule, season, workers=8, log=print):
    """Attach complete game deployments; retain explicit fallback for failures."""
    def load(game):
        pk = game.get("pk")
        if not pk:
            return None, "missing gamePk"
        try:
            raw = cached_json(f"{MLB}/game/{pk}/boxscore",
                              paths.raw_dir(season) / "boxscores" / f"{pk}.json")
            d = parse_boxscore(raw)
            validate_deployment(d, league)
            return d, None
        except Exception as e:
            return None, f"{type(e).__name__}: {e}"
    from collections import Counter
    errors = Counter()
    matched = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for game, (deployment, error) in zip(schedule, executor.map(load, schedule)):
            if deployment is not None:
                game["deployment"] = deployment
                matched += 1
            else:
                game.pop("deployment", None)
                errors[error] += 1
    report = {"games": len(schedule), "matched": matched, "fallback": len(schedule)-matched,
              "errors": dict(errors.most_common(10))}
    log(f"Historical deployment coverage: {report}")
    return report


def main():
    import argparse
    from pathlib import Path
    from ..model.league import League
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--league", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--min-coverage", type=float, default=.95)
    args = parser.parse_args()
    if Path(args.league).resolve() == Path(args.output).resolve():
        parser.error("choose a separate output league")
    lg = League.load(args.league)
    if lg.season != args.season or not lg.schedule:
        parser.error("league must contain the requested historical schedule")
    report = attach_deployments(lg,lg.schedule,args.season)
    if report["matched"]/report["games"] < args.min_coverage:
        raise RuntimeError(f"Deployment coverage below threshold: {report}")
    lg.meta["historical_deployment"] = report
    lg.save(args.output)


if __name__ == "__main__":
    main()
