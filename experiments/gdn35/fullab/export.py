"""Redacted public artifacts. Never include prompts, tokens, raw logs or ShareGPT IDs."""
import gzip,hashlib,json,sys,re
from pathlib import Path
from collections import Counter
from datetime import datetime
from audit import check,read
from scoring import quality,repetition
from summarize import batches,one,full

def digest(b):
    return hashlib.sha256(b).hexdigest()
def save(path,obj):
    Path("evidence",path).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")

def first(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)) if len(a)!=len(b) else None)

def runtime(name):
    p=Path(name)
    log=(p/"run.log").read_text(errors="replace")
    times=[datetime.fromisoformat((p/k).read_text().strip()) if (p/k).exists() else None for k in ("started","done")]
    config=next(l for l in log.splitlines() if l.startswith("CONFIG"))
    assert "enable_prefix_caching=True" in config and "FULL_DECODE_ONLY" in config
    assert "num_gpu_blocks=740," in config or "smoke" in name
    load=[float(re.search("^INIT_"+key+" ([0-9.]+)",log,re.M)[1]) for key in ("START","END")]
    return dict(start=times[0].isoformat(),end=times[1] and times[1].isoformat(),wall=times[1] and (times[1]-times[0]).total_seconds(),
        initialization=load[1]-load[0],warm=sum(x["elapsed"] for x in read(p/"raw.jsonl") if x["phase"] in ("init","probe")),
        flags=log.splitlines()[0],config=config,raw_sha=digest((p/"raw.jsonl").read_bytes()),
        audit=json.loads((p/"audit.json").read_text()),
        hashes={f:digest((p/f).read_bytes()) for f in ("main.py","workload.py","compact.py","watch.py","boundary.py","layout.py","launch.sh","vllm_ascend/ops/gdn.py","vllm_ascend/ops/triton/fla/chunk_scaled_dot_kkt.py")})

def export(rounds):
    with gzip.open("evidence/paired.jsonl.gz","wt",encoding="utf8") as stream:
        for turn in rounds:
            pairs=zip(batches("A"+turn),batches("B"+turn),strict=True)
            for a,b in pairs:
                d=dict(turn=turn,ds=a["ds"],kind=a["kind"],eligible=a["eligible"],clip=a["clip"],
                       group=digest(a["group"].encode())[:16],index=a["index"])
                for name,r in zip("AB",(a,b)):
                    s=r["seed"]
                    info=dict(elapsed=r["elapsed"],seed=s["elapsed"] if s else 0,
                       counters=r["stats"][0][0],seed_counters=s["stats"][0][0] if s else None,
                       seed_tokens=len(s["requests"][0]["ids"]) if s else 0,requests=[])
                    for q in r["requests"]:
                        info["requests"].append(dict(prompt=q["prompt"],cached=q["cached"],finish=q["finish"],
                          accepted=sum(q["accepted"]),proposed=len(q["accepted"]),length=len(q["ids"]),
                          ttft=q["ttft"],seconds=q["seconds"],eos=q["ids"][-1]==248046,
                          score=quality(r["ds"],q["id"],tuple(q["ids"])),repeat4=repetition(q["ids"])))
                    d[name]=info
                d["first"]=[first(q["ids"],p["ids"]) for q,p in zip(a["requests"],b["requests"],strict=True)]
                d["seed_first"]=first(a["seed"]["requests"][0]["ids"],b["seed"]["requests"][0]["ids"]) if a["seed"] else None
                print(json.dumps(d,separators=(",",":")),file=stream)
if __name__=="__main__":
    Path("evidence").mkdir(exist_ok=True)
    names=["Asmoke","Bsmoke"]+[a+"micro" for a in "ATLQDRB"]+["A1","B1","B2","A2"]
    names+=[tag+"share" for tag in ("A1","B1","B2","A2")]
    for name in names:check(name,name.removesuffix("share")[-1] in "12")
    save("runtime.json",{name:runtime(name) for name in names})
    save("results.json",full())
    export("12")
    save("micro.json",{a:one(list(batches(a+"micro","micro"))) for a in "ATLQDRB"})
    save("manifest.json",json.loads(Path("manifest.json").read_text()))
