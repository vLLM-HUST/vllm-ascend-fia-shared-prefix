"""One engine/arm per process. Raw response ids remain on the experiment host."""
import os
import hashlib
import json
import subprocess
import time
from pathlib import Path

from vllm import SamplingParams
from vllm.v1.engine.output_processor import RequestState


def run(l,tok,args):
    backend=os.environ["BACKEND"]
    prefix=os.environ["PREFIX"]=="1"
    parent=os.environ["PARENT"]=="1"
    jobs=[json.loads(line) for line in Path("../jobs.jsonl").open()]
    warm=next(j for j in jobs if j["ds"]=="qasper" and len(j["items"])>=4 and j["clipped"]>0)
    print("ARM",backend,args,Path("../manifest.json").read_text())
    l.collective_rpc("stats")
    params = SamplingParams(temperature=0, max_tokens=8192, ignore_eos=False)
    from vllm.v1.core.sched.scheduler import Scheduler

    import boundary
    if prefix: boundary.install()
    accepted = {}
    reqmap = {}
    raw = Scheduler.make_spec_decoding_stats

    def acceptance(self, *args, **kw):
        if "request_id" in kw:
            accepted.setdefault(kw["request_id"], []).append(kw["num_accepted_tokens"])
        return raw(self, *args, **kw)

    Scheduler.make_spec_decoding_stats = acceptance
    original = RequestState.make_request_output

    def record(self, new_token_ids, *args, **kwargs):
        t = time.perf_counter() - start
        key = self.external_req_id
        reqmap[key] = self.request_id
        if new_token_ids:
            first.setdefault(key, t)
            chunks.setdefault(key, []).append(len(new_token_ids))
        result = original(self, new_token_ids, *args, **kwargs)
        if result is not None and result.finished:
            done[key] = time.perf_counter() - start
        return result

    RequestState.make_request_output = record
    start = 0

    def batch(kind, index, phase, items, detail=False, op=False):
        nonlocal start
        boundary.arm = arm
        boundary.mode = kind if arm=="S" else None
        token = items[0][1][4096] if boundary.mode == "seed" else None
        l.collective_rpc("set_arm", args=(arm, detail, op,token))
        accepted.clear()
        reqmap.clear()
        first.clear()
        done.clear()
        chunks.clear()
        prompts = [{"prompt_token_ids": p} for k, p in items]
        wall = time.time_ns()
        start = time.perf_counter()
        outputs = l.generate(prompts, params, use_tqdm=False)
        assert len(outputs)==len(items)
        elapsed = time.perf_counter() - start
        finish = time.time_ns()
        stats = l.collective_rpc("stats")
        requests = []
        for (k, p), r in zip(items, outputs, strict=True):
            res = r.outputs[0]
            rid = r.request_id
            requests.append(
                {
                    "id": k,
                    "prompt": len(p),
                    "sha": hashlib.sha256(str(p).encode()).hexdigest(),
                    "cached": r.num_cached_tokens,
                    "accepted": accepted.get(reqmap[rid], []),
                    "ids": list(res.token_ids),
                    "chunks": chunks[rid],
                    "finish": res.finish_reason,
                    "stop": res.stop_reason,
                    "ttft": first[rid],
                    "seconds": done[rid],
                }
            )
        row = {
            "backend":backend,"ds":job["ds"],"group":job["group"],"eligible":eligible,"clip":job["clipped"],
            "arm": arm,
            "rep": rep,
            "phase": phase,
            "kind": kind,
            "index": index,
            "wall": wall,
            "finish": finish,
            "elapsed": elapsed,
            "stats": stats,
            "requests": requests,
        }
        if stats[0][0]!=stats[1][0]:
            raise RuntimeError(stats)
        with open("raw.jsonl","a") as f:
            print(json.dumps(row, default=str), file=f)
        print(
            "ROW",
            tag,
            phase,
            kind,
            index,
            round(elapsed, 3),
            [r["cached"] for r in requests],
            [len(r["ids"]) for r in requests],
            stats[0][0],
            flush=True,
        )
        return row

    first = {}
    done = {}
    chunks = {}


    def case(j,start,kind,phase,detail=False):
        nonlocal arm,eligible,job
        job=j
        items=j["items"][start:start+4]
        seed=j["seed"]
        eligible=kind=="hot" and boundary.route("S",seed,[p for k,p in items])=="S"
        arm="S" if prefix and eligible else "C"
        boundary.proof=None
        l.reset_prefix_cache()
        if kind=="hot":
            sr=batch("seed",start,phase,[("seed",seed)])
            assert sr["requests"][0]["cached"]==0
            if arm=="S":
                boundary.authorize(sr,seed)
        row=batch(kind,start,phase,items,detail)
        boundary.proof=None
        if kind=="cold":
            assert all(c[3]==0 for c,e in row["stats"]) if not parent or prefix else True
        if eligible:
            assert all(r["cached"]==(4096 if arm=="S" else 2048) for r in row["requests"])
            for c,events in row["stats"]:
                assert c[3]==(30 if parent else 0),c
                assert c[4]==(30 if parent else 0),c
        if phase=="probe" and eligible:
            assert all(c[0]>0 and c[1]>0 for c,e in row["stats"])
        return row

    arm=job=eligible=None
    tag=backend
    rep=args[0]
    case(warm,0,"cold","init")
    case(warm,0,"hot","probe",True)
    case(next(j for j in jobs if j["ds"]=="field" and max(len(p) for _,p in j["items"])<10000),0,"cold","probe")
    mini=[j for j in jobs if j["ds"]=="qasper" and len(j["items"])>=4 and j["clipped"]>0][1:5]
    if rep in ("smoke","micro"):
        for j in mini:
            case(j,0,"hot","micro")
        case(next(j for j in jobs if j["ds"]=="qasper" and len(j["items"])<4),0,"hot","fallback")
        if rep=="micro" and backend in ("A","B"):
            with open("profile.log","w") as f:
                prof=subprocess.Popen(["msprof","--sys-devices=0,1","--sys-period=42",
                    "--sys-hardware-mem=on","--sys-hardware-mem-freq=100",
                    "--output="+str(Path("profile").absolute())],stdout=f,stderr=f)
                time.sleep(8)
                for _ in range(3):
                    case(warm,0,"cold","profile")
                    case(warm,0,"hot","profile")
                print("PROFILE",prof.wait())
        if rep=="smoke":
            case(next(j for j in jobs if j["ds"]=="gsm8k" and j["group"]=="1"),0,"hot","smoke")
            case(next(j for j in jobs if j["ds"]=="share"),0,"cold","smoke")
            if backend=="B":
                edge=next(j for j in jobs if j["group"]=="1911.11025")
                for _ in range(8):
                    case(edge,0,"hot","boundary_check")
        return
    assert rep in ("1","2")
    for j in jobs:
        if len(args)>1 and j["ds"] not in args[1:]: continue
        for offset in range(0,len(j["items"]),4):
            for kind in (("cold","hot") if j["seed"] else ("cold",)):
                case(j,offset,kind,"measure")
