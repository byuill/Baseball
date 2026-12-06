"""Prepare one score-calibration sample from a frozen preseason league and MLB observations.

This writes observations separately. It never modifies the input league or fits
weights. The operator must attest the league's true preseason provenance.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bbsim.model.league import League
from bbsim.data import sources
from bbsim.data.build import BAT_MAP,_counts
from bbsim.engine.score_calibration import load_sample

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--league",required=True);p.add_argument("--year",required=True,type=int)
    p.add_argument("--cutoff",required=True);p.add_argument("--out",required=True)
    p.add_argument("--attest-preseason",action="store_true",required=True)
    a=p.parse_args()
    lg=League.load(a.league);root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
    idmap={t.id:t.abbr for t in lg.teams.values()}
    games={}
    for g in sources.schedule(a.year):
        if g.get("gameType")!="R" or g.get("status",{}).get("abstractGameState")!="Final":continue
        aw,ho=g["teams"]["away"],g["teams"]["home"]
        if "score" not in aw or "score" not in ho or aw["score"]==ho["score"]:continue
        games[str(g["gamePk"])]=(idmap[aw["team"]["id"]],idmap[ho["team"]["id"]],aw["score"],ho["score"])
    if set(games)!={str(g.get("pk")) for g in lg.schedule}:
        raise ValueError("Frozen league must contain the complete scored regular-season schedule")
    c={}
    for row in sources.season_stats("hitting",a.year):
        for k,v in _counts(row["stat"],BAT_MAP,1.).items():c[k]=c.get(k,0)+v
    if c["R"]!=sum(r[2]+r[3] for r in games.values()):
        raise ValueError("Observed runs do not reconcile between schedule and player totals")
    obs={k:c[k]/c["PA"] for k in ("K","BB","HR")}
    obs["BABIP"]=(c["H"]-c["HR"])/(c["AB"]-c["K"]-c["HR"]+c["SF"])
    obs.update({k:c[k]/(2*len(games)) for k in ("2B","3B","SB","CS","GIDP")})
    scorefile=f"scores_{a.year}.csv"
    with (root/scorefile).open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["pk","away","home","away_runs","home_runs"])
        for pk,row in games.items():w.writerow([pk,*row])
    item={"year":a.year,"league":os.path.relpath(Path(a.league).resolve(),root.resolve()),
          "scores":scorefile,"cutoff":a.cutoff,"preseason_inputs_attested":True,"actions":obs}
    load_sample(item,root)
    (root/f"sample_{a.year}.json").write_text(json.dumps(item,indent=2))
    print(json.dumps(item,indent=2))
if __name__=="__main__":main()
