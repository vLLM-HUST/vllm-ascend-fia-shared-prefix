"""Check the fused kernel binary before any request may use it."""
import torch,torch_npu,json,os
from time import perf_counter

def case(lengths,shared=False,repeat=0):
    n=sum(lengths)
    dev="npu"
    def rand(*dims):
        return torch.randn(*dims,dtype=torch.bfloat16,device=dev)
    q,k=[torch.nn.functional.normalize(rand(n,8,128).float(),dim=-1).bfloat16() for _ in range(2)]
    v=rand(n,16,128)
    beta=torch.sigmoid(rand(n,16))
    g=-torch.rand(n,16,dtype=torch.float32,device=dev)
    seqlens=torch.tensor(lengths,dtype=torch.int32,device=dev)
    a=rand(4,16,128,128)
    poison=a.clone()
    a[1:]=a[0].expand(3,-1,-1,-1)
    def step(init,scale):
        return torch_npu.npu_chunk_gated_delta_rule(q,k,v,beta=beta,initial_state=init,
            actual_seq_lengths=seqlens,scale=scale,g=g)
    ref=step(a,128**-0.5)
    private=step(poison,128**-0.5)
    assert not torch.equal(ref[0][lengths[0]],private[0][lengths[0]])
    if not shared:
        return
    out=step(poison,117.0)
    errors=[(x.float()-y.float()).abs().max().item() for x,y in zip(out,ref)]
    print(json.dumps(dict(lengths=lengths,max_error=errors)),flush=True)
    assert errors==[0,0]
    assert all(torch.equal(x,y) for x,y in zip(step(poison,128**-0.5),private))
    if repeat:
        for j in range(4):
            i=j in (1,2)
            start,end=(torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(repeat):
                step(poison if i else a,117.0 if i else 128**-0.5)
            end.record()
            end.synchronize()
            print(json.dumps(dict(shared=i,us=start.elapsed_time(end)*1000/repeat)),flush=True)
if __name__=="__main__":
    torch.manual_seed(17)
    for lens in ([22,17,24,26],[79,41,72,50],[2070,2065,2072,2074]):
        case(lens,True,20)
