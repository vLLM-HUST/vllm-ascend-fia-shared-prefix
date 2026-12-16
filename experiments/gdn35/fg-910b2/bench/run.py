"""Isolated engine runs. Raw prompts and answers stay private."""
import json,os,sys,hashlib,time,inspect
from pathlib import Path
from collections import defaultdict
ROOT=Path(os.environ['FG'])
ARM=os.environ['ARM']
def write(name,obj):
    with open(name,"a") as f:
        print(json.dumps(obj,default=str),file=f,flush=True)
def main():
    global ARM
    from vllm import LLM,SamplingParams
    from vllm.v1.engine.output_processor import RequestState
    from vllm.v1.core.sched.scheduler import Scheduler
    from hust_fg import admission
    if os.getenv('SCHED_TRACE')=='1':
        from vllm.v1.core.single_type_kv_cache_manager import MambaManager
        fn=MambaManager.get_num_blocks_to_allocate
        sig=inspect.signature(fn)
        def allocate(self,*a,**kw):
            d=sig.bind(self,*a,**kw).arguments
            blocks=d['new_computed_blocks']
            n=fn(self,*a,**kw)
            if blocks:
                last=blocks[-1]
                write('scheduler.jsonl',dict(req=d['request_id'],block=last.block_id,
                    current=last.block_hash in self.cached_blocks_this_step,
                    before=last.ref_cnt,n=n,capacity=self.block_pool.num_gpu_blocks,
                    local=d['num_local_computed_tokens'],total=d['num_tokens']))
            return n
        MambaManager.get_num_blocks_to_allocate=allocate
    assert ARM in ("A","F","G","FG")
    batch=int(os.getenv("BATCH","4"))
    jobs=[json.loads(line) for line in (ROOT/"data/jobs.jsonl").open()]
    params=SamplingParams(temperature=0,max_tokens=8192,ignore_eos=False)
    start=time.perf_counter()
    options=dict(model="/models/Qwen3.5-35B-A3B",seed=0,tensor_parallel_size=2,
        dtype="bfloat16",max_model_len=65536,max_num_seqs=batch,max_num_batched_tokens=10240 if batch==4 else 20480,
        gpu_memory_utilization=0.85,language_model_only=True,enable_prefix_caching=True,
        speculative_config={"method":"mtp","num_speculative_tokens":1},
        worker_extension_cls="hust_fg.evidence.WorkerStats",enforce_eager=False,
        compilation_config={"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,4,8]+([16] if batch==8 else [])})
    if os.getenv("BLOCKS"):
        options["num_gpu_blocks_override"]=int(os.environ["BLOCKS"])
    write("config.jsonl",dict(opts=options,arm=ARM))
    llm=LLM(**options)
    cfg=llm.llm_engine.vllm_config
    print("ENGINE",cfg.cache_config,cfg.compilation_config.cudagraph_mode,flush=True)
    assert cfg.cache_config.enable_prefix_caching and cfg.speculative_config.num_speculative_tokens==1
    assert cfg.compilation_config.cudagraph_mode.name=="FULL_DECODE_ONLY"
    def stats():
        return llm.collective_rpc("fg_stats",args=(True,))
    init=stats()
    assert len(init)==2 and all(x["installed"] for x in init)
    write("config.jsonl",dict(init_s=time.perf_counter()-start,cache=cfg.cache_config,stats=init,
          model=str(cfg.model_config),spec=str(cfg.speculative_config),graph=str(cfg.compilation_config)))
    raw=Scheduler.make_spec_decoding_stats
    sign=inspect.signature(raw)
    old=RequestState.make_request_output
    def acc(self,*args,**kw):
        d=kw if not args else sign.bind(self,*args,**kw).arguments
        invalid=(d.get("num_invalid_spec_tokens") or {}).get(d["request_id"],0)
        accept[d["request_id"]].append([d["num_draft_tokens"]-invalid,d["num_accepted_tokens"]])
        return raw(self,*args,**kw)
    def tokens(self,new_token_ids,*args,**kw):
        key=self.external_req_id
        rid[key]=self.request_id
        if new_token_ids:
            if os.getenv("HUST_FG_AUDIT")=="1":
                self.fg_zero=(getattr(self,"fg_zero",0)+1 if not any(new_token_ids) else 0)
                if self.fg_zero>=12:
                    raise RuntimeError("audit failed: 12 consecutive zero-only decode steps")
            first.setdefault(key,time.perf_counter()-start)
            chunks[key].append(len(new_token_ids))
        result=old(self,new_token_ids,*args,**kw)
        if result and result.finished:
            done[key]=time.perf_counter()-start
        return result
    Scheduler.make_spec_decoding_stats=acc
    RequestState.make_request_output=tokens
    def run(job,kind,phase,items,salt=False):
        nonlocal start,first,done,rid,accept,chunks
        first,done,rid,accept,chunks={},{},{},defaultdict(list),defaultdict(list)
        prompts=[dict(prompt_token_ids=p,**({"cache_salt":f"fg-{i}"} if salt else {})) for i,(k,p) in enumerate(items)]
        assert all(len(p)+8192<=65536 for _,p in items)
        start=time.perf_counter()
        wall=time.time_ns()
        admission.events.clear()
        admission.samples.clear()
        outputs=llm.generate(prompts,params,use_tqdm=False)
        elapsed=time.perf_counter()-start
        end=time.time_ns()
        st=stats()
        rec=[]
        for (key,p),out in zip(items,outputs,strict=True):
            y=out.outputs[0]
            i=out.request_id
            assert list(out.prompt_token_ids)==p
            if salt: assert out.num_cached_tokens==0
            rec.append(dict(id=key,sha=hashlib.sha256(str(p).encode()).hexdigest(),
                cached=out.num_cached_tokens,prompt=len(p),ids=list(y.token_ids),
                ttft=first[i],seconds=done[i],finish=y.finish_reason,stop=y.stop_reason,
                chunks=chunks[i],mtp=accept[rid[i]],text=y.text))
        row=dict(arm=ARM,ds=job["ds"],group=job["group"],kind=kind,phase=phase,elapsed=elapsed,
                 start=wall,end=end,requests=rec,stats=st,
                 admission=dict(admission.events),pages=admission.samples.copy())
        write("raw.jsonl",row)
        print(ARM,job["ds"],job["group"],phase,kind,round(elapsed,3),[x["cached"] for x in rec],
              [len(x["ids"]) for x in rec],st[0]["counts"],flush=True)
    first,done,rid,accept,chunks=None,None,None,None,None
    def reset():
        llm.reset_prefix_cache()
    sel=lambda ds:[j for j in jobs if j['ds']==ds]
    qs=[x for x in sel('qasper') if len(x["items"])==4 and x["clipped"] and x["seed"]]
    gs=sel("gsm8k")
    def hot(job,phase):
        reset()
        run(job,"seed",phase,[("seed",job["seed"])])
        run(job,"hot",phase,job["items"])
    if sys.argv[1]=="cycle":
        base=Path.cwd()
        proc=None
        for index,entry in enumerate(json.loads(os.environ["CYCLE"])):
            ARM,mode,minimum,private=entry
            if mode=="profile" and proc is None:
                from traffic import profiler
                if not index:
                    hot(qs[-1],"warm")
                proc=profiler("model-hbm",os.getenv("PROFILE_DEVICES","0,1"),int(os.environ["PROFILE_SECONDS"]))
            assert proc is None or mode=="profile"
            folder=base/f"{index:02}-{ARM}"
            folder.mkdir()
            os.chdir(folder)
            reset()
            if os.getenv("HUST_FG_ADMISSION")=="1":
                assert admission.installed
                admission.select('G' in ARM or 'P' in ARM)
            worker_arm=ARM.replace('P','').replace('D','') or 'A'
            selected=llm.collective_rpc("fg_select",args=(worker_arm,minimum,private))
            assert len(selected)==2 and all(tuple(x)==("F" in ARM,"G" in ARM) for x in selected)
            write("config.jsonl",dict(index=index,arm=ARM,mode=mode,minimum=minimum,private=private,workers=selected))
            stats()
            hot(qs[-1],"warm")
            if mode=="profile":
                assert proc is not None and proc.poll() is None
                for job in (qs[0],gs[1]):
                    hot(job,"profile")
            elif mode.startswith("long"):
                assert batch==8
                long=[json.loads(line) for line in (ROOT/"data/long.jsonl").open()]
                for ds in ("qasper","gsm8k"):
                    for job in [j for j in long if j["ds"]==ds][:int(mode[4:])]:
                        hot(job,"constructed")
            elif mode=="smoke":
                hot(qs[0],"smoke")
                run(qs[0],"salt","smoke",qs[0]["items"],True)
                hot(gs[1],"smoke")
                reset()
                run(sel("field")[0],"cold","smoke",sel("field")[0]["items"][:3])
            else:
                for seq in (qs,gs,sel('field'),sel('share')):
                    for job in seq[:int(mode)]:
                        reset()
                        run(job,"cold","measure",job["items"])
                        if job["seed"]:
                            hot(job,"measure")
            Path("engine.log").write_text("COMPLETE\n")
            os.chdir(base)
        if proc is not None:
            assert not proc.wait()
            from traffic import integrate
            rows=[]
            for path in sorted(base.glob("??-*/raw.jsonl")):
                for line in path.read_text().splitlines():
                    b=json.loads(line)
                    if b["phase"]!="profile":continue
                    row={k:b[k] for k in ("arm","ds","group","kind","phase","start","end","elapsed")}
                    row["tokens"]=sum(len(r["ids"]) for r in b["requests"])
                    row["folder"]=path.parent.name
                    rows.append(row)
            Path("model-hbm.json").write_text(json.dumps(integrate("model-hbm",rows),indent=2))
        print("COMPLETE",flush=True)
        return
    hot(qs[-1],"warm")
    if sys.argv[1].startswith("long"):
        assert batch==8
        jobs=[json.loads(line) for line in (ROOT/"data/long.jsonl").open()]
        for ds in ("qasper","gsm8k"):
            for job in sel(ds)[:int(sys.argv[1][4:])]:
                hot(job,"constructed")
    elif sys.argv[1]=="smoke":
        hot(qs[0],"smoke")
        run(qs[0],"salt","smoke",qs[0]["items"],True)
        hot(gs[1],"smoke")
        reset()
        run(sel("field")[0],"cold","smoke",sel("field")[0]["items"][:3])
    else:
        n=int(sys.argv[1])
        for seq in (qs,gs,sel('field'),sel('share')):
            for job in seq[:n]:
                reset()
                run(job,"cold","measure",job["items"])
                if job["seed"]:
                    hot(job,"measure")
    print("COMPLETE",flush=True)
if __name__=="__main__":
    main()
