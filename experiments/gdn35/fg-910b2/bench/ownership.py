"""Synthetic pointer-layout regression only. Never called in engine benchmarks."""
import torch,torch_npu,numpy as np
from types import SimpleNamespace as NS
from hust_fg.parent import inspect_copy,keep_conv
from hust_fg.fia import qualify
from hust_fg.dispatch import Dispatch

def main():
    import vllm
    from vllm.platforms import current_platform
    print(current_platform)
    from vllm_ascend.patch.worker.patch_mamba_utils import prepare_mamba_copy_by_layer,_do_mamba_copy_block_npu
    from vllm_ascend.ops.triton.batch_memcpy import batch_memcpy_kernel
    keys=['q0','q1','q2','q3']
    children=[4,2,5,3]
    names=[str(i) for i in range(30)]
    ctx={name:NS(kv_cache=(torch.randn((6,3,4096),device="npu",dtype=torch.bfloat16),
                           torch.randn((6,16,128,128),device="npu"))) for name in names}
    reqs={k:NS(req_id=k,block_ids=[[1,x]],prompt_token_ids=[7]*2048+[x]*6,
                num_computed_tokens=2048,cache_salt="one") for k,x in zip(keys,children)}
    r=NS(input_batch=NS(req_ids=keys),requests=reqs,mamba_state_idx=dict.fromkeys(keys,1),
        compilation_config=NS(static_forward_context=ctx),
        kv_cache_config=NS(kv_cache_groups=[NS(layer_names=names)]))
    o=NS(scheduled_new_reqs=list(reqs.values()),num_scheduled_tokens=dict.fromkeys(keys,6),
         scheduled_spec_decode_tokens={},preempted_req_ids=None)
    class Buffer:
        def __init__(self,x):
            self.np=np.array(x,dtype=np.int64)
        def copy_to_gpu(self,n):
            self.gpu=torch.from_numpy(self.np[:n]).npu()
            return self.gpu
    meta={name:([],[],[]) for name in names}
    descriptors=[]
    for d in children:
        for name in names:
            for a in ctx[name].kv_cache:
                item=(a[1].data_ptr(),a[d].data_ptr(),a[1].nbytes)
                descriptors.append(item)
                for v,t in zip(item,meta[name]):
                    t.append(v)
    src,dst,size=map(Buffer,zip(*descriptors))
    b=NS(offset=240,mamba_group_ids=[0],mamba_spec=NS(block_size=2048),
        _layer_copy_metadata=meta,src_ptrs=src,dst_ptrs=dst,sizes=size)
    assert len(inspect_copy(r,o,b))==30
    for field,value in [('cache_salt','other'),('num_computed_tokens',0),('block_ids',[[1,2]])]:
        original=getattr(reqs[keys[0]],field)
        setattr(reqs[keys[0]],field,value)
        assert not inspect_copy(r,o,b)
        setattr(reqs[keys[0]],field,original)
    o.preempted_req_ids={keys[3]}
    assert not inspect_copy(r,o,b)
    o.preempted_req_ids=None
    src.np[-1]+=256
    assert not inspect_copy(r,o,b)
    src.np[-1]-=256
    original=torch.stack([x.kv_cache[1] for x in ctx.values()])
    keep_conv(b)
    prepare_mamba_copy_by_layer(b)
    assert b.offset==120
    _do_mamba_copy_block_npu(b)
    for m in ctx.values():
        conv=m.kv_cache[0]
        assert torch.equal(conv[2:],conv[1:2].expand_as(conv[2:]))
    assert torch.equal(original,torch.stack([x.kv_cache[1] for x in ctx.values()]))
    pages=[[1,x] for x in children]
    assert qualify(pages,[131]*4,['a']*4,2,128)
    assert not qualify(pages,[131]*4,['a','b','a','a'],2,128)
    assert not qualify(pages[:3],[131]*3,['a']*3,2,128)
    assert not qualify(pages[:3]+pages[:1],[131]*4,['a']*4,2,128)
    dispatch=Dispatch()
    dispatch.min_prefix=2048
    dispatch.update(o)
    assert dispatch.cohort
    o.scheduled_new_reqs=[]
    o.preempted_req_ids={keys[2]}
    dispatch.update(o)
    assert not dispatch.cohort
    print("PASS 30 layers, non-monotone private slots, conv only, changed source, salt, miss, preemption, padding, alias")
if __name__=="__main__":main()
