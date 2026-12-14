"""Fail closed on missing batches, prompt changes, wrong owners or counter drift."""
from collections import Counter
from pathlib import Path
import json,hashlib,sys

def read(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)

def check(path,full):
    path=Path(path)
    arm=path.name[0]
    rows=list(read(path/"raw.jsonl"))
    counts=Counter()
    manifest=json.loads(Path("manifest.json").read_text())
    assert hashlib.sha256(Path("jobs.jsonl").read_bytes()).hexdigest()==manifest["jobs"]
    share=path.name.endswith("share")
    if not (path/"done").exists():
        # Archived A2 died *after* the last field batch. Never accept a
        # partial primary dataset. The ordered manifest check below is mandatory.
        import os
        assert os.getenv("ARCHIVED_A2")=="1" and path.name=="A2" and full
        assert len(rows)==2555 and rows[-1]["ds"]=="share"
        assert "Worker proc VllmWorker-0 died" in (path/"run.log").read_text(errors="replace")
    if full:
        rows=[r for r in rows if r["phase"]!="measure" or (r["ds"]=="share")==share]
    assert "FULL_DECODE_ONLY" in (path/"run.log").read_text(errors="replace")
    evidence=[]
    for i,r in enumerate(rows):
        assert r["backend"]==arm
        c=r["stats"][0][0]
        assert c==r["stats"][1][0]
        assert all(q["finish"] in ("stop","length") and 0<len(q["ids"])<=8192 and
                   all(n in (0,1) for n in q["accepted"]) for q in r["requests"])
        if r["kind"]=="seed":
            assert r["requests"][0]["cached"]==0
        if r["kind"]=="hot":
            seed=rows[i-1]
            assert seed["kind"]=="seed" and seed["group"]==r["group"] and seed["index"]==r["index"]
        if r["eligible"] and r["kind"]=="hot":
            assert len(r["requests"])==4
            deep=arm in "BR"
            assert r["arm"]==("S" if deep else "C")
            target=4096 if deep else 2048
            assert all(q["cached"]==target for q in r["requests"])
            assert c[3:]==([30,30] if arm in "GB" else [0,0])
            for rank,(_,events) in enumerate(r["stats"]):
                sch=next(e for e in events if e[0]=="schedule")
                assert len(sch[2])==4 and sum(sch[1])==sum(q["prompt"]-target for q in r["requests"])
                blocks=[x[3] for x in sch[2]]
                n=target//2048
                assert len({tuple(t[0][:n]) for t in blocks})==1
                assert len({t[0][n] for t in blocks})==4
                if deep:
                    proof=[e for e in seed["stats"][rank][1] if e[0]=="boundary"]
                    assert len(proof)==1
                    assert all([g[1] for g in t]==proof[0][3] for t in blocks)
                plans=[e for e in events if e[0]=="plan"]
                assert sum(p[-1] for p in plans)==30
                for _,gid,order,parents,idx,dst,table,layers in plans:
                    assert len(set(parents))==1 and len(set(dst))==4 and not set(dst)&set(parents)
                    assert all(t[j]==d and t[n-1]==p for t,j,d,p in zip(table,idx,dst,parents))
                if arm=="B" and r["phase"]=="probe":
                    assert sum(e[0]=="equal" and all(e[1]) for e in events)==30
                if r["phase"]=="probe":
                    evidence.append([rank,sch,plans])
            counts["verified"]+=1
        elif arm!="G":
            assert c[3:]==[0,0]
        if r["kind"]=="cold" and r["ds"]=="share":
            assert all(q["cached"]==0 for q in r["requests"])
        counts["target"]+=c[0]
        counts["draft"]+=c[1]
        counts["padding"]+=c[2]
        counts["accepted"]+=sum(sum(q["accepted"]) for q in r["requests"])
        counts["rejected"]+=sum(q["accepted"].count(0) for q in r["requests"])
    assert min(counts[k] for k in ("verified","target","draft","accepted","rejected"))>0
    if full:
        it=iter(r for r in rows if r["phase"]=="measure")
        for j in read("jobs.jsonl"):
            if (j["ds"]=="share")!=share:continue
            for start in range(0,len(j["items"]),4):
                for kind in (("cold","seed","hot") if j["seed"] else ("cold",)):
                    r=next(it)
                    assert (r["ds"],r["group"],r["index"],r["kind"])==(j["ds"],j["group"],start,kind)
                    items=[("seed",j["seed"])] if kind=="seed" else j["items"][start:start+4]
                    if kind=="cold" and any(q["cached"] for q in r["requests"]):
                        # Cold reset does not preclude native intra-batch hits after chunking.
                        assert r["arm"]=="C" and not r["stats"][0][0][3]
                        for _,events in r["stats"]:
                            fresh=[t for e in events if e[0]=="schedule" for t in e[2]]
                            assert len(fresh)==len(items)
                            for pos,(_,size,hit,groups) in enumerate(fresh):
                                assert size==len(items[pos][1]) and hit==r["requests"][pos]["cached"]
                                if not hit: continue
                                n=hit//2048
                                assert n and hit==n*2048
                                assert any(items[idx][1][:hit+1]==items[pos][1][:hit+1] and
                                    tab[0][:n]==groups[0][:n] and tab[0][n]!=groups[0][n] and
                                    all(u[n-1]==v[n-1] and u[n-1]!=v[n] for u,v in zip(tab[1:],groups[1:]))
                                    for idx,(_,_,_,tab) in enumerate(fresh[:pos]))
                                counts["intra_rank_checks"]+=1
                    for (k,p),q in zip(items,r["requests"],strict=True):
                        assert k==q["id"] and q["sha"]==hashlib.sha256(str(p).encode()).hexdigest()
        assert next(it,None) is None
    print(path,counts)
    (path/"audit.json").write_text(json.dumps(dict(counters=counts,probe=evidence)))

if __name__=="__main__":
    for path in sys.argv[1:]:
        check(path,path.removesuffix("share") in ("A1","A2","B1","B2"))
