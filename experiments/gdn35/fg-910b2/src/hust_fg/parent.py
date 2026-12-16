"""Join only new, homogeneous prompts with verified native Mamba copies."""
import os
import numpy as np
import torch
from .evidence import counts,note

def inspect_copy(r,o,b):
    if b is None or not b.offset:
        return {}
    counts["native_copy_bytes"]+=int(b.sizes.np[:b.offset].sum())
    ids=list(r.input_batch.req_ids)
    req={x.req_id:x for x in o.scheduled_new_reqs}
    if len(ids)!=4 or set(req)!=set(ids) or set(o.num_scheduled_tokens)!=set(ids):
        return {}
    if o.scheduled_spec_decode_tokens or getattr(o,"preempted_req_ids",None):
        return {}
    bs=b.mamba_spec.block_size
    hit=req[ids[0]].num_computed_tokens
    if hit<=0 or hit%bs or not b.mamba_group_ids:
        return {}
    for k in ids:
        v=req[k]
        if getattr(v,'lora_request',None) is not None or getattr(v,'prompt_embeds',None) is not None or getattr(v,'mm_features',None):
            return {}
        if (v.num_computed_tokens!=hit or not v.prompt_token_ids or o.num_scheduled_tokens[k]<=2 or
            o.num_scheduled_tokens[k]+hit!=len(v.prompt_token_ids) or
            v.prompt_token_ids[:hit]!=req[ids[0]].prompt_token_ids[:hit] or
            getattr(v,"cache_salt",None)!=getattr(req[ids[0]],"cache_salt",None)):
            return {}
    ctx=r.compilation_config.static_forward_context
    # Native scheduler owns the blocks. Key the decision on the actual copy
    # descriptors, not on a historical hit, an inferred layer offset or text.
    layers=[]
    ownership=[]
    for gid in b.mamba_group_ids:
        tables=[r.requests[k].block_ids[gid] for k in ids]
        parents=[t[hit//bs-1] for t in tables]
        dst=[t[r.mamba_state_idx[k]] for t,k in zip(tables,ids)]
        if (len(set(parents))!=1 or parents[0]<=0 or parents[0] in dst or
            len(set(dst))!=4 or min(dst)<=0):
            return {}
        ownership.append([gid,parents[0],*dst])
        for name in r.kv_cache_config.kv_cache_groups[gid].layer_names:
            if len(ctx[name].kv_cache)!=2:
                return {}
            conv,state=ctx[name].kv_cache
            if tuple(state.shape[1:])!=(16,128,128) or state.dtype!=torch.float32:
                return {}
            layers.append((conv,state,parents[0],dst,name,gid))
    if len(layers)!=30 or b.offset!=2*4*len(layers):
        return {}
    src=b.src_ptrs.np[:b.offset].reshape(4,-1,2)
    dsts=b.dst_ptrs.np[:b.offset].reshape(4,-1,2)
    sizes=b.sizes.np[:b.offset].reshape(4,-1,2)
    if not (np.all(src==src[:1]) and np.all(sizes[:,:,1]==1048576)):
        return {}
    plan={}
    for j,(conv,state,parent,dst,name,gid) in enumerate(layers):
        for i,x in enumerate((conv,state)):
            ptr=x.data_ptr()
            stride=x.stride(0)*x.element_size()
            if int(src[0,j,i])!=ptr+stride*parent or any(
                    int(dsts[row,j,i])!=ptr+stride*block for row,block in enumerate(dst)):
                return {}
        plan[name]=(state.data_ptr(),parent,dst,gid)
    if len(plan)!=30:
        return {}
    note("parent_valid",parent=parent,children=dst,hit=hit,rows=4,groups=ownership,bytes=int(sizes[:,:,1].sum()))
    return plan

def keep_conv(b):
    n=b.offset
    meta=getattr(b,"_layer_copy_metadata",{})
    for src,dst,size in meta.values():
        if len(size)!=8 or any(x!=1048576 for x in size[1::2]):
            raise RuntimeError("Unexpected per-layer GDN copy layout")
    for group in meta.values():
        for values in group:
            values[:]=values[::2]
    for buf in (b.src_ptrs,b.dst_ptrs,b.sizes):
        buf.np[:n//2]=buf.np[:n:2].copy()
    counts["copy_elided_bytes"]+=int(n//2)*1048576
    b.offset=n//2

def selftest():
    # Never send a private marker to an unqualified runtime.
    import torch_npu
    from pathlib import Path
    import json,hashlib
    root=Path(os.environ["ASCEND_OPP_PATH"])
    receipt=json.loads((root.parent/"receipt.json").read_text())
    native=root/"built-in/op_impl/ai_core/tbe/kernel/ascend910b/ops_transformer/chunk_gated_delta_rule"
    binary,=native.glob("ChunkGatedDeltaRule_*.o")
    if hashlib.sha256(binary.read_bytes()).hexdigest()!=receipt["files"][str(root.parent/"binary"/binary.name)]:
        raise RuntimeError("GDN binary mismatch")
    with torch.random.fork_rng(devices=[torch.npu.current_device()],device_type="npu"):
        from .check import case
        case([22,17,24,26],True)
    note("gdn_selftest")

class Shared:
    def __init__(self):
        self.plan={}
        self.buf=None
        self.ready=False
        self.fla=False
        self.used=set()
        self.pending=None
    def reset(self):
        self.plan.clear()
        self.used.clear()
        self.pending=None
        self.layer=None
    def gather(self,original,state,indices,has_initial_state,*,output_dtype=None):
        counts["gather"]+=1
        if not self.plan:
            return original(state,indices,has_initial_state,output_dtype=output_dtype)
        name=self.layer
        if name not in self.plan or name in self.used or output_dtype!=(None if self.fla else torch.bfloat16):
            raise RuntimeError("GDN layer dispatch changed")
        ptr,parent,dst,gid=self.plan[name]
        if ptr!=state.data_ptr():
            raise RuntimeError("GDN layer pointer changed")
        if os.getenv("HUST_FG_AUDIT")=="1" or not any(self.plan[x][3]==gid for x in self.used):
            if indices.tolist()!=dst or not has_initial_state.all().item():
                raise RuntimeError("GDN state ownership mismatch")
        if self.buf is None:
            self.buf=torch.empty((4,16,128,128),device=state.device,dtype=output_dtype or state.dtype)
        self.buf[0].copy_(state[parent].transpose(-1,-2) if self.fla else state[parent])
        self.pending=self.buf
        self.used.add(name)
        return self.buf

    def phase6(self,original,*a,**kw):
        counts["phase6"]+=1
        if self.pending is None:
            return original(*a,**kw)
        from vllm_ascend.device.device_op import l2norm_fwd
        meta=kw["prebuilt_meta"]
        if (not self.fla or a or kw["initial_state"] is not self.pending or
            abs(kw["scale"]-128**-0.5)>1e-7 or meta.keep_meta is not None or
            len(meta.cu_seqlens_host)!=5):
            raise RuntimeError("Unqualified GDN Phase 6 path")
        def norm(x):
            return l2norm_fwd(x.contiguous()).contiguous().transpose(1,2).contiguous()
        v=kw["v"]
        result=kw["fused_fwd"](norm(kw["q"]),norm(kw["k"]),v.transpose(1,2).contiguous(),
            kw["g"].float().contiguous(),kw["beta"].to(v.dtype).contiguous(),
            initial_state=self.pending,output_final_state=True,chunk_size=64,
            cu_seqlens=meta.cu_seqlens_host,chunk_indices=meta.chunk_indices_chunk64_host,
            scale=117.,layout="BNSD",use_exp2=False,use_qk_l2norm_in_kernel=False,
            allow_neg_eigval=False,disable_recompute=True,state_v_first=False)
        self.pending=None
        counts["parent_chunk"]+=1
        return result[0],result[1].transpose(-1,-2).contiguous()

    def chunk(self,original,*args,**kwargs):
        counts["chunk"]+=1
        if self.pending is not None:
            if kwargs.get("initial_state") is not self.pending or abs(kwargs["scale"]-128**-0.5)>1e-7:
                raise RuntimeError("Unexpected chunk signature")
            kwargs["scale"]=117.0
            self.pending=None
            counts["parent_chunk"]+=1
        return original(*args,**kwargs)
