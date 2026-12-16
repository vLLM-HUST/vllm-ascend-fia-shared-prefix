"""Run against private archives to compare decisions across repeated requests."""
from audit import read
from collections import defaultdict
import json
from pathlib import Path
def observations(tag):
    for file in (tag,tag+"share"):
        for r in read(Path(file)/"raw.jsonl"):
            if r["phase"]!="measure" or (r["ds"]=="share")!=file.endswith("share"): continue
            if r["kind"]=="seed": continue
            for q in r["requests"]:
                yield r["ds"]+"."+r["kind"],q
def compare(tag):
    count=defaultdict(lambda:dict(n=0,different=0,first_token=0,changed_stop=0))
    for (k,a),(m,b) in zip(observations(tag+"1"),observations(tag+"2"),strict=True):
        assert k==m and a["sha"]==b["sha"] and a["id"]==b["id"]
        d=count[k]
        d["n"]+=1
        d["different"]+=a["ids"]!=b["ids"]
        d["first_token"]+=a["ids"][0]!=b["ids"][0]
        d["changed_stop"]+=a["finish"]!=b["finish"]
    return count
if __name__=="__main__":
    edge=[r for r in read("Bsmoke/raw.jsonl") if r["phase"]=="boundary_check" and r["kind"]=="hot"]
    info=dict(lengths=[[len(q["ids"]) for q in r["requests"]] for r in edge],
              distinct=[len({tuple(r["requests"][i]["ids"]) for r in edge}) for i in range(4)])
    print(json.dumps(dict(A=compare("A"),B=compare("B"),edge=info),indent=2))
