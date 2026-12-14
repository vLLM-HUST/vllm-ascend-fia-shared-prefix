"""Independently recompute report values from the redacted pair file, stdlib only."""
import json,gzip,math
from pathlib import Path
from collections import defaultdict
from statistics import mean

def quantile(x):
    return sorted(x)[math.ceil(.95*len(x))-1]

def calc(batch,tag):
    rs=[p[tag] for p in batch]
    q=[x for r in rs for x in r["requests"]]
    t=sum(r["elapsed"] for r in rs)
    alltime=t+sum(r["seed"] for r in rs)
    n=len(q)
    tokens=sum(x["length"] for x in q)
    return dict(n=n,score=mean(x["score"] for x in q),rps=n/t,tps=tokens/t,
                net_rps=n/alltime,net_tps=tokens/alltime,
                ttft=mean(x["ttft"] for x in q),p95=quantile([x["seconds"] for x in q]),
                net_p95=quantile([r["seed"]+x["seconds"] for r in rs for x in r["requests"]]),
                accept=100*sum(x["accepted"] for x in q)/sum(x["proposed"] for x in q),
                target=sum(r["counters"][0] for r in rs),draft=sum(r["counters"][1] for r in rs),
                parent=sum(r["counters"][3] for r in rs),cached=sum(x["cached"] for x in q),
                truncated=sum(x["finish"]=="length" for x in q),tokens=tokens)

def check(root):
    report=json.loads((root/"results.json").read_text())
    groups=defaultdict(list)
    with gzip.open(root/"paired.jsonl.gz","rt") as f:
        for l in f:
            p=json.loads(l)
            hits=[x["cached"] for x in p["B"]["requests"]]
            labels=("all","eligible" if p["eligible"] else "fallback",
                    "hit" if min(hits)>0 else "mixed" if max(hits)>0 else "miss")
            for label in labels:
                groups[p["ds"]+"."+p["kind"]+"."+label].append(p)
    assert groups.keys()==report.keys()
    for name,pairs in groups.items():
        for i in (0,1,2):
            r=report[name]["rounds"][i-1] if i else report[name]["merged"]
            subset=[p for p in pairs if not i or p["turn"]==str(i)]
            for tag in "AB":
                for k,v in calc(subset,tag).items():
                    assert math.isclose(v,r[tag][k],abs_tol=1e-8),(name,i,tag,k,v,r[tag][k])
            assert sum(x is not None for p in subset for x in p["first"])==r["changed"]
        print(name,len(pairs),"OK")
if __name__=="__main__":
    check(Path("evidence"))
