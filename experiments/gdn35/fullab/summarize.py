"""Aggregate matched batches, retaining both engine and seed-inclusive metrics."""
import json,math,sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
import numpy as np
from audit import read
from scoring import quality,repetition

def batches(name,phase="measure"):
    if phase=="measure":
        yield from _rows(name,phase,False)
        yield from _rows(name+"share",phase,True)
    else:
        yield from _rows(name,phase,None)

def _rows(name,phase,share):
    last=None
    for r in read(Path(name)/"raw.jsonl"):
        if r["phase"]!=phase: continue
        if share is not None and (r["ds"]=="share")!=share:continue
        if r["kind"]=="seed":
            last=r
            continue
        if phase=="measure":
            assert r["rep"]==name[1]
        r["seed"]=last
        last=None
        assert bool(r["seed"])==(r["kind"]=="hot")
        yield r
    assert last is None

def pct95(values):
    return sorted(values)[math.ceil(.95*len(values))-1]

def one(rows):
    req=[q for x in rows for q in x["requests"]]
    ds=rows[0]["ds"]
    t=sum(x["elapsed"] for x in rows)
    s=sum(x["seed"]["elapsed"] for x in rows if x["seed"])
    tok=sum(len(q["ids"]) for q in req)
    seedtok=sum(len(x["seed"]["requests"][0]["ids"]) for x in rows if x["seed"])
    accept=sum(sum(q["accepted"]) for q in req)
    proposed=sum(len(q["accepted"]) for q in req)
    def times(key):
        return [q[key]+(r["seed"]["elapsed"] if r["seed"] else 0) for r in rows for q in r["requests"]]
    out=dict(n=len(req),batches=len(rows),eligible=sum(x["eligible"] for x in rows),
        tokens=tok,length=tok/len(req),seed_tokens=seedtok,elapsed=t,seed_seconds=s,
        rps=len(req)/t,tps=tok/t,p95=pct95([q["seconds"] for q in req]),ttft=mean(q["ttft"] for q in req),
        net_rps=len(req)/(s+t),net_tps=tok/(s+t),net_all_tps=(tok+seedtok)/(s+t),
        net_p95=pct95(times("seconds")),net_ttft=mean(times("ttft")),
        cached=sum(q["cached"] for q in req),hits=sum(q["cached"]>0 for q in req),
        prompt=sum(q["prompt"] for q in req),eos=sum(q["ids"][-1]==248046 for q in req),
        stopped=sum(q["finish"]=="stop" for q in req),truncated=sum(q["finish"]=="length" for q in req),
        accepted=accept,proposed=proposed,accept=100*accept/proposed if proposed else None,
        score=mean(quality(ds,q["id"],tuple(q["ids"])) for q in req),
        repeat4=mean(repetition(q["ids"]) for q in req))
    for index,k in enumerate(["target","draft","padded","parent","chunk"]):
        out[k]=sum(x["stats"][0][0][index] for x in rows)
        out["seed_"+k]=sum(x["seed"]["stats"][0][0][index] for x in rows if x["seed"])
    return out

def delta(a,b):
    return {k:100*(b[k]/a[k]-1) for k in ("rps","tps","p95","ttft","net_rps","net_tps","net_p95","net_ttft","net_all_tps")}

def intervals(pairs):
    # One row per cluster, both rounds accumulated. Never resample single tokens.
    groups=defaultdict(lambda: np.zeros((2,7)))
    for pair in pairs:
        for i,r in enumerate(pair):
            g=groups[r["group"]][i]
            g[5]+=r["elapsed"]
            g[6]+=r["elapsed"]+(r["seed"]["elapsed"] if r["seed"] else 0)
            for q in r["requests"]:
                g[:5]+=[1,quality(r["ds"],q["id"],tuple(q["ids"])),sum(q["accepted"]),len(q["accepted"]),int(q["finish"]=="length")]
    x=np.array(list(groups.values()))
    rng=np.random.default_rng(20261213)
    samples=[]
    for _ in range(50):
        y=x[rng.integers(len(x),size=(100,len(x)))].sum(1)
        n,score,ac,pro,tr,t,net=y.transpose(2,1,0)
        def diff(v):return v[1]-v[0]
        samples.append(np.stack([diff(score/n),100*diff(ac/np.maximum(pro,1)),100*diff(tr/n),100*(t[0]/t[1]-1),100*(net[0]/net[1]-1)]))
    limits=np.percentile(np.concatenate(samples,axis=1),[2.5,97.5],axis=1)
    return dict(clusters=len(x),**dict(zip(("score","accept","truncation","rps","net_rps"),limits.T.tolist())))

def compare(pairs,ci=False):
    a,b=map(one,zip(*pairs))
    d=delta(a,b)
    changes=first=seed_changes=0
    for x,y in pairs:
        assert all(x[k]==y[k] for k in ("ds","group","kind","index","eligible"))
        if x["seed"]:
            assert x["seed"]["requests"][0]["sha"]==y["seed"]["requests"][0]["sha"]
            seed_changes+=x["seed"]["requests"][0]["ids"]!=y["seed"]["requests"][0]["ids"]
        for q,p in zip(x["requests"],y["requests"],strict=True):
            assert (q["sha"],q["id"])==(p["sha"],p["id"])
            changes+=q["ids"]!=p["ids"]
            first+=q["ids"][0]!=p["ids"][0]
    r=dict(A=a,B=b,delta=d,changed=changes,first=first,summary_changed=seed_changes)
    if ci:r["ci"]=intervals(pairs)
    return r

def full():
    grouped=defaultdict(list)
    for turn in ("1","2"):
        for x,y in zip(batches("A"+turn),batches("B"+turn),strict=True):
            cache=[q["cached"] for q in y["requests"]]
            hit="hit" if min(cache)>0 else ("mixed" if max(cache)>0 else "miss")
            for label in ("all", "eligible" if x["eligible"] else "fallback",hit):
                grouped[x["ds"]+"."+x["kind"]+"."+label].append((x,y))
    out={}
    for k,pairs in grouped.items():
        out[k]=dict(merged=compare(pairs,k.endswith(".all")),
            rounds=[compare([p for p in pairs if p[0]["rep"]==rep]) for rep in ("1","2")])
    return out

if __name__=="__main__":
    if sys.argv[1:] == ["micro"]:
        data={tag:one(list(batches(tag+"micro","micro"))) for tag in "ATLQDRB"}
    else:
        data=full()
    print(json.dumps(data,indent=2,allow_nan=False))
