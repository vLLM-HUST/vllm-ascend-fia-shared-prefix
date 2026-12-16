"""GDN microbench: kernel-only vs native FP32 gather plus kernel. No APC simulation."""
import torch,torch_npu,json,time
from traffic import profiler
from fia_probe import capture
from hust_fg.fla import case
from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd as op

def main():
    from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states
    torch.manual_seed(42)
    case([22,17,24,26],True)
    lengths=[22,17,24,26]
    n=sum(lengths)
    def rand(*dims):
        return torch.randn(*dims,dtype=torch.bfloat16,device='npu')
    q,k=[torch.nn.functional.normalize(rand(n,8,128).float(),dim=-1).bfloat16() for _ in range(2)]
    v=rand(n,16,128)
    beta=torch.sigmoid(rand(n,16))
    g=-torch.rand(n,16,dtype=torch.float32,device="npu")
    lens=torch.tensor(lengths,dtype=torch.int32,device="npu")
    ids=torch.arange(4,dtype=torch.int32,device="npu")
    valid=torch.ones(4,dtype=torch.bool,device="npu")
    # Independent test fixture: physical source blocks with identical data.
    # These buffers are never used by the engine or counted as APC events.
    count=320
    state=torch.randn((count,1,16,128,128),dtype=torch.float32,device="npu")
    private=state.expand(-1,4,-1,-1,-1).contiguous()
    base=private.transpose(-1,-2).contiguous()
    q,k,v=[x.transpose(0,1).unsqueeze(0).contiguous() for x in (q,k,v)]
    beta=beta.unsqueeze(0)
    g=g.unsqueeze(0)
    scratch=torch.empty_like(base[0])
    def steps(mode,shared):
        for i in range(count):
            if mode=='gather':
                if shared:
                    scratch[0].copy_(state[i,0].transpose(-1,-2))
                    init=scratch
                else:
                    init=gather_ssm_states(private[i],ids,valid).transpose(-1,-2).contiguous()
            else:
                init=base[i]
            y=op(q,k,v,g,beta,initial_state=init,output_final_state=True,chunk_size=64,
                 cu_seqlens=(0,22,39,63,89),chunk_indices=(0,0,1,0,2,0,3,0),
                 scale=117. if shared else 128**-0.5,layout="BNSD",use_exp2=False,
                 use_qk_l2norm_in_kernel=False,allow_neg_eigval=False,disable_recompute=True,
                 state_v_first=False)[:2]
        return y
    graphs={}
    for mode in ('kernel','gather'):
        for arm in 'AG':
            graph,out=capture(lambda:steps(mode,arm=='G'))
            graph.replay()
            graphs[mode,arm]=(graph,out)
            if arm=='G':
                assert all(torch.equal(a,b) for a,b in zip(graphs[mode,'A'][1],out))
    proc=profiler('fla320-hbm','0',55)
    with open('fla320-windows.jsonl','x') as f:
        for mode in ('kernel','gather'):
            for arm in 'AGGA':
                graph=graphs[mode,arm][0]
                graph.replay()
                torch.npu.synchronize()
                start=time.time_ns()
                for i in range(20):
                    graph.replay()
                torch.npu.synchronize()
                end=time.time_ns()
                row=dict(start=start,end=end,arm=arm,prefix=mode,steps=count*20,us=(end-start)/1e3/(count*20))
                print(json.dumps(row),file=f,flush=True)
                print(row,flush=True)
    assert not proc.wait()
if __name__=="__main__":
    main()
