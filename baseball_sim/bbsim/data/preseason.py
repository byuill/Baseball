"""Import dated preseason projection archives and known roster moves.

The manifest is a user-supplied provenance attestation, not independent proof
of archive publication date. Never fetch current/rest-of-season projections
as a substitute. Validate every input before changing the league.
"""
from __future__ import annotations
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
from copy import deepcopy
from .projections import load_projection_file, apply_projections
from ..model.depth import build_all_depth, validate_team

def date(s):return dt.date.fromisoformat(s)

def apply_archive(lg,manifest_path,target,cutoff,ensemble_report=None):
    if ensemble_report is not None and (ensemble_report.get("format")!="bbsim-ensemble-1" or int(ensemble_report["through"])>=target):
        raise ValueError("Ensemble weights must be validated before target season")
    manifest_path=Path(manifest_path)
    m=json.loads(manifest_path.read_text())
    cutoff=date(cutoff)
    if int(m["target"])!=target or cutoff.year>target:
        raise ValueError("archive target/cutoff mismatch")
    if max(lg.meta.get("stats_seasons",[target-1]))>=target:
        raise ValueError("target-year statistics in league")
    items=[]
    for item in m.get("files",[]):
        if item["system"].lower() not in ("steamer","zips","fangraphsdc","atc","thebat","thebatx"):
            raise ValueError("not a supported full-season projection system")
        if item["kind"] not in ("bat","pit") or not item.get("source"):
            raise ValueError("archive kind or source missing")
        if date(item["published"])>cutoff or item.get("scope")!="preseason":
            raise ValueError("projection not attested as preseason by cutoff")
        path=manifest_path.parent/item["path"]
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest.lower()!=item["sha256"].lower():raise ValueError("archive hash mismatch")
        kind,rows=load_projection_file(path)
        if kind!=item["kind"]:raise ValueError("projection kind mismatch")
        # Require MLBAM IDs and complete outcome fields; avoid silent zeros.
        needed={"K","BB","HR","H"}
        seen=set()
        for r in rows:
            pid=r.get("mlbam")
            if not pid or pid in seen or not needed<=set(r):
                raise ValueError("projection requires unique MLBAM IDs and K/BB/HR/H")
            seen.add(pid)
        if not rows:raise ValueError("empty projection file")
        items.append((item,rows))
    if not items:raise ValueError("no projection archives")
    work=deepcopy(lg); reports=[]
    # Average available projections per player/role, equal system weights.
    # Rate/count averages retain the systems' playing-time estimates.
    from collections import defaultdict
    groups=defaultdict(list); systems=set()
    for item,rows in items:
        tag=(item["system"],item["kind"])
        if tag in systems:raise ValueError("duplicate archive system/role")
        systems.add(tag)
        for r in rows:groups[(item["kind"],r["mlbam"])].append((item,r))
    for (kind,pid),group in groups.items():
        if pid not in work.players:continue
        p=work.players[pid];rows=[r for _,r in group]
        from .projections import BAT_FIELDS,PIT_FIELDS
        fields=BAT_FIELDS if kind=="bat" else PIT_FIELDS
        common=set.intersection(*(set(r) for r in rows))
        line={k:sum(r[k] for r in rows)/len(rows) for k in fields if k in common}
        if ensemble_report is not None:
            from .ensemble import blend_lines
            inputs={item["system"]:r for item,r in group}
            prov=p.proj.get("provenance",{}).get(kind,{})
            if p.proj.get(kind) and prov.get("target")==target and prov.get("through",target)<target:
                inputs["historical_forecast"]=p.proj[kind]
            line=blend_lines(inputs,kind,ensemble_report)
        p.proj[kind]=line
        p.proj["system"]="preseason_ensemble"
        p.proj["team"]=work.team_of(pid) or p.orig_team or ""
        p.proj.setdefault("provenance",{})[kind]={"target":target,"cutoff":cutoff.isoformat(),
            "sources":[{k:i[k] for k in ("system","published","source","sha256")} for i,_ in group]}
    for item,rows in items:
        reports.append({"system":item["system"],"kind":item["kind"],"rows":len(rows),
                        "matched":sum(r["mlbam"] in work.players for r in rows)})
    work.meta["preseason_archive"]={"target":target,"cutoff":cutoff.isoformat(),"files":reports}
    build_all_depth(work,only_auto=True)
    return work,reports

def apply_known_moves(lg,path,cutoff):
    """Apply explicitly dated, known roster moves; no speculation or future info.

    CSV: date,mlbam,from_team,to_team,active. Empty team means free agency.
    Players must already be in the league's historical player database.
    """
    cutoff=date(cutoff)
    with Path(path).open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    work=deepcopy(lg); affected=set(); seen=set()
    for r in sorted(rows,key=lambda x:x["date"]):
        if date(r["date"])>cutoff:raise ValueError("transaction after cutoff")
        pid=int(r["mlbam"]);a=r["from_team"].strip();b=r["to_team"].strip()
        if pid not in work.players or any(t and t not in work.teams for t in (a,b)):
            raise ValueError("unknown player/team")
        tag=(r["date"],pid,a,b)
        if tag in seen or a==b:raise ValueError("duplicate/no-op transaction")
        seen.add(tag)
        if (work.team_of(pid) or "")!=a:raise ValueError("transaction origin mismatch")
        active=r["active"].strip().lower()
        if active not in ("true","false","1","0"):raise ValueError("active must be boolean")
        work.move_player(pid,b or None,active=active in ("true","1"))
        affected.update(t for t in (a,b) if t)
    from ..model.depth import build_depth
    for abbr in affected:
        t=work.teams[abbr]
        # Fill active vacancies or trim overfull rosters from their own pool.
        from .build import select_active
        ids=list(dict.fromkeys(t.roster+t.reserves))
        t.roster=select_active(work,ids);t.reserves=[pid for pid in ids if pid not in t.roster]
        build_depth(t,work)
        problems=validate_team(t,work)
        if problems:raise ValueError(f"{abbr}: {problems}")
    work.meta["known_moves"]={"cutoff":cutoff.isoformat(),"rows":len(rows),
                             "sha256":hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    return work

def main():
    import argparse
    from ..model.league import League
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--league",required=True);p.add_argument("--output",required=True)
    p.add_argument("--target",type=int,required=True);p.add_argument("--cutoff",required=True)
    p.add_argument("--manifest");p.add_argument("--moves");p.add_argument("--ensemble-report")
    a=p.parse_args()
    if not (a.manifest or a.moves):p.error("provide --manifest and/or --moves")
    if Path(a.league).resolve()==Path(a.output).resolve():p.error("choose a new output")
    lg=League.load(a.league)
    if a.moves:lg=apply_known_moves(lg,a.moves,a.cutoff)
    if a.manifest:lg,report=apply_archive(lg,a.manifest,a.target,a.cutoff,json.loads(Path(a.ensemble_report).read_text()) if a.ensemble_report else None);print(json.dumps(report,indent=2))
    lg.save(a.output)
if __name__=="__main__":main()
