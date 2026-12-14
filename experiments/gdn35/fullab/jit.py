"""Post hoc attribution diagnostic. File creation is a proxy for a cold compilation."""
import json
from pathlib import Path
from collections import defaultdict
from audit import read

def correlate(arm):
    root=Path(arm)
    kernels=[p.stat().st_mtime_ns for p in (root/"home/.triton/cache").glob("*/chunk_scaled_dot_kkt_fwd_kernel.npubin")]
    out=defaultdict(lambda:dict(n=0,over4=0,compile=0,over4_compile=0,seconds=0.,compile_batch_seconds=0.))
    for r in read(root/"raw.jsonl"):
        if r["phase"]!="measure" or (r["ds"]=="share")!=arm.endswith("share"):continue
        item=out[r["ds"]+"."+r["kind"]]
        hit=any(r["wall"]<=t<=r["finish"] for t in kernels)
        item["n"]+=1
        item["over4"]+=r["elapsed"]>4
        item["compile"]+=hit
        item["over4_compile"]+=hit and r["elapsed"]>4
        item["seconds"]+=r["elapsed"]
        item["compile_batch_seconds"]+=r["elapsed"]*hit
    return dict(binaries=len(kernels),groups=out)
if __name__=="__main__":
    print(json.dumps({arm:correlate(arm) for arm in ("A1","B1","B2","A2","A1share","B1share","B2share","A2share")},indent=2))
