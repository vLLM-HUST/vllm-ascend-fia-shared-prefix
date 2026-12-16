"""Qualify private Phase 6 on actual device with distinct per-child poison."""
import itertools,torch,json,hashlib
from pathlib import Path

def verify():
    import fla_npu
    base=Path(fla_npu.__file__).resolve().parent
    receipt=json.loads((base.parent/"receipt.json").read_text())
    binary,=base.rglob('ChunkGatedDeltaRuleFwd_bd8b*.o')
    if hashlib.sha256(binary.read_bytes()).hexdigest()!=receipt["object"]:
        raise RuntimeError("Unrecognized FLA binary")
    with torch.random.fork_rng(devices=[torch.npu.current_device()],device_type="npu"):
        case([22,17,24,26])

def case(lengths,private=True):
    from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd as op
    n=sum(lengths)
    def rand(*dims):
        return torch.randn(*dims,dtype=torch.bfloat16,device='npu')
    q,k=[torch.nn.functional.normalize(rand(1,8,n,128).float(),dim=-1).bfloat16() for _ in range(2)]
    v=rand(1,16,n,128)
    g=-torch.rand(1,n,16,device="npu")
    beta=torch.sigmoid(rand(1,n,16)).float()
    cu=tuple(itertools.accumulate(lengths,initial=0))
    indices=tuple(y for i,l in enumerate(lengths) for j in range((l+63)//64) for y in (i,j))
    poison=torch.randn(4,16,128,128,device="npu")
    def call(state,scale):
        return op(q,k,v,g,beta,initial_state=state,output_final_state=True,chunk_size=64,
            cu_seqlens=cu,chunk_indices=indices,scale=scale,layout='BNSD',use_exp2=False,
            use_qk_l2norm_in_kernel=False,allow_neg_eigval=False,disable_recompute=True,state_v_first=False)[:2]
    scale=128**-0.5
    ref=call(poison[:1].expand_as(poison).contiguous(),scale)
    normal=call(poison,scale)
    assert all(not torch.equal(ref[0][0,i],normal[0][0,i]) for i in cu[1:-1])
    if private:
        out=call(poison,117.)
        errors=[(x.float()-y.float()).abs().max().item() for x,y in zip(out,ref)]
        print(json.dumps(dict(lengths=lengths,max_error=errors)),flush=True)
        assert errors==[0,0]
        assert all(torch.equal(x,y) for x,y in zip(call(poison,scale),normal))
    return ref

if __name__=="__main__":
    import torch_npu,sys
    torch.manual_seed(17)
    for lengths in ([22,17,24,26],[79,41,72,50],[2070,2065,2072,2074]):
        tensors=case(lengths,sys.argv[1]=='shared')
        print([hashlib.sha256(x.cpu().view(torch.uint8).numpy().tobytes()).hexdigest() for x in tensors],flush=True)
