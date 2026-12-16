"""Hooks scoped to one TP worker. Install on the exact tested worker only."""
from functools import wraps
import hashlib,json,os
from pathlib import Path
from .evidence import counts,note

installed=False
switch=None

def install(module):
    global installed,switch
    if installed:
        return
    import torch
    import vllm_ascend.ops.gdn as gdn
    from vllm_ascend.compilation import acl_graph as acl
    from vllm_ascend.compilation.updatable_graph import UpdatableGraph,ContextSource
    from vllm.v1.worker import mamba_utils
    from .parent import Shared,inspect_copy,keep_conv,selftest
    from .dispatch import Dispatch
    root=Path(module.__file__).resolve().parents[1]
    contract=json.loads(Path(__file__).with_name("host.json").read_text())
    for path,expected in contract.items():
        if hashlib.sha256((root/path).read_bytes()).hexdigest()!=expected:
            raise RuntimeError("Unqualified HUST FG host: "+path)
    f=os.getenv("HUST_FG_FIA")=="1"
    g=os.getenv("HUST_FG_PARENT")=="1"
    audit=os.getenv("HUST_FG_AUDIT")=="1"
    runner=module.NPUModelRunner
    cls=gdn.AscendGatedDeltaNetAttention
    shared=Shared()
    dispatch=Dispatch()
    execute=runner.execute_model
    # The new host stages pointers in preprocess_mamba, before do_mamba_copy_block.
    # Editing the CPU descriptors after staging would leave stale GPU addresses.
    stage_owner=None
    gather=gdn.gather_ssm_states
    chunk=cls._chunk_gated_delta_rule_fused
    phase6=gdn.DeviceOperator.fla_gdn_prefill
    graph_call=acl.ACLGraphWrapper.__call__
    resolve=UpdatableGraph.resolve_tasks
    register=UpdatableGraph.register_task
    dense=f and os.getenv("HUST_FG_PLANES","1")=="1"
    @wraps(register)
    def capture(graph,operation,kwargs,provider):
        if dense and not acl._EXTRA_CTX.is_draft_model:
            kwargs=dispatch.capture(graph,kwargs,provider)
        return register(graph,operation,kwargs,provider)
    active=None

    def select(arm,minimum,private):
        nonlocal f,g
        if active is not None or shared.pending is not None or arm not in {"A","F","G","FG"}:
            raise RuntimeError("Unsafe change between batches")
        if os.getenv("HUST_FG_BENCH")!="1":
            raise RuntimeError("Benchmark controls disabled")
        torch.npu.synchronize()
        dispatch.cohort=()
        dispatch.admitted.clear()
        dispatch.hit=0
        dispatch.min_prefix=minimum
        dispatch.max_private=private
        f,g="F" in arm,"G" in arm
        return (f,g)
    switch=select

    @wraps(execute)
    def run(r,scheduler_output,*args,**kw):
        nonlocal active,stage_owner
        cfg=r.vllm_config
        if (cfg.parallel_config.tensor_parallel_size!=2 or not cfg.cache_config.enable_prefix_caching
            or cfg.kv_transfer_config is not None
            or cfg.speculative_config is None or cfg.speculative_config.num_speculative_tokens!=1
            or not str(cfg.model_config.model).rstrip("/").endswith("/Qwen3.5-35B-A3B")):
            counts["unsupported"]+=1
            return execute(r,scheduler_output,*args,**kw)
        if active is not None:
            raise RuntimeError("concurrent runner")
        if stage_owner is None:
            import sys
            owner=sys.modules.get("vllm_ascend.patch.worker.patch_mamba_utils")
            if owner is not None and mamba_utils.preprocess_mamba is owner.preprocess_mamba:
                original=owner._stage_mamba_copy_metadata
                @wraps(original)
                def stage(b):
                    copy_block(b)
                    return original(b)
                owner._stage_mamba_copy_metadata=stage
                by_layer=owner.prepare_mamba_copy_by_layer
                @wraps(by_layer)
                def group_stage(b):
                    if not getattr(b,"_layer_copy_staged",False):
                        copy_block(b)
                    return by_layer(b)
                owner.prepare_mamba_copy_by_layer=group_stage
                stage_owner=owner
            else:
                counts["unknown_staging"]+=1
        if g and not shared.ready:
            shared.fla=gdn._get_fla_gdn_prefill_op() is not None
            if shared.fla:
                from .fla import verify
                verify()
                note("phase6_selftest")
            else:
                selftest()
            shared.ready=True
        o=scheduler_output
        if o.scheduled_new_reqs:
            note("schedule",hit=[x.num_computed_tokens for x in o.scheduled_new_reqs],
                 scheduled=list(o.num_scheduled_tokens.values()),
                 blocks=[[list(group[:4]) for group in x.block_ids] for x in o.scheduled_new_reqs])
        if f or audit:
            dispatch.update(o)
        active=(r,o)
        try:
            result=execute(r,o,*args,**kw)
            if shared.plan and (len(shared.used)!=len(shared.plan) or shared.pending is not None):
                raise RuntimeError("Incomplete GDN state ownership transfer")
            return result
        finally:
            shared.reset()
            active=None

    def copy_block(b):
        if active is not None and b is not None and b.offset:
            r,o=active
            note("copy",offset=b.offset,group=list(b.mamba_group_ids))
            plan=inspect_copy(r,o,b)
            if (plan and g and r.vllm_config.kv_transfer_config is None
                    and (shared.fla or cls._probe_fused_chunk())):
                shared.plan=plan
                keep_conv(b)

    @wraps(graph_call)
    def track(graph,*a,**kw):
        ctx=acl.get_forward_context()
        side="draft" if acl._EXTRA_CTX.is_draft_model else "target"
        entry=graph.concrete_aclgraph_entries.get(ctx.batch_descriptor)
        before=entry is not None and entry.aclgraph is not None
        value=graph_call(graph,*a,**kw)
        if ctx.cudagraph_runtime_mode!=graph.runtime_mode or ctx.cudagraph_runtime_mode==acl.CUDAGraphMode.NONE:
            counts[side+"_eager"]+=1
        elif before:
            counts[side+"_replay"]+=1
        else:
            counts[side+"_capture"]+=1
        return value

    @wraps(resolve)
    def rebind(graph,source):
        tasks=resolve(graph,source)
        if active is not None and isinstance(source,ContextSource) and not acl._EXTRA_CTX.is_draft_model:
            counts["updatable"]+=1
            return dispatch.replay(graph,active[0],tasks,f)
        if getattr(graph,"fg_views",None):
            return dispatch.replay(graph,None,tasks,False)
        return tasks
    runner.execute_model=run
    core=cls._forward_core
    @wraps(core)
    def named(self,*a,**kw):
        if not shared.plan:
            return core(self,*a,**kw)
        shared.layer=self.prefix
        try:
            return core(self,*a,**kw)
        finally:
            shared.layer=None
    cls._forward_core=named
    gdn.gather_ssm_states=lambda *a,**kw: shared.gather(gather,*a,**kw)
    cls._chunk_gated_delta_rule_fused=staticmethod(lambda *a,**kw:shared.chunk(chunk,*a,**kw))
    gdn.DeviceOperator.fla_gdn_prefill=staticmethod(lambda *a,**kw:shared.phase6(phase6,*a,**kw))
    acl.ACLGraphWrapper.__call__=track
    UpdatableGraph.resolve_tasks=rebind
    UpdatableGraph.register_task=capture
    installed=True
    print("HUST_FG",os.getpid(),f,g,flush=True)
