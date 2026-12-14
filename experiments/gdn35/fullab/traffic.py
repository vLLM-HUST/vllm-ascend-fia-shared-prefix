"""Integrate 100 Hz msprof HBM bandwidth on the two devices, MB/s -> GB."""
import sqlite3,itertools,json
from pathlib import Path
from audit import read

def measure(tag):
    root=Path(tag+"micro")
    samples=[]
    for device in (0,1):
        (p,)=list((root/"profile").glob(f"PROF*/device_{device}/sqlite/hbm.db"))
        with sqlite3.connect(p.resolve().as_uri()+"?mode=ro",uri=True) as db:
            for event in ("read","write"):
                samples.append((event,db.execute("select timestamp,sum(bandwidth) from HBMbwData where event_type=? group by timestamp order by timestamp",(event,)).fetchall()))
    out={k:[] for k in ("cold","seed","hot","inclusive")}
    for r in read(root/"raw.jsonl"):
        if r["phase"]!="profile": continue
        t0,t1=r["wall"],r["finish"]
        v=dict(read=0.,write=0.,outputs=sum(len(q["ids"]) for q in r["requests"]),scheduled=sum(q["prompt"]-q["cached"] for q in r["requests"]))
        for event,s in samples:
            assert s[0][0]<=t0<t1<=s[-1][0]
            v[event]+=sum(max(0,min(t1,b)-max(t0,a))*bw for (a,_),(b,bw) in itertools.pairwise(s))/1e12
        v["total"]=v["read"]+v["write"]
        out[r["kind"]].append(v)
        if r["kind"]=="hot":
            out["inclusive"].append({k:x+out["seed"][-1][k] for k,x in v.items()})
    assert all(len(w)==3 for w in out.values())
    return out
if __name__=="__main__":
    print(json.dumps({tag:measure(tag) for tag in "AB"},indent=2))
