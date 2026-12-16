"""GDN microbench: kernel-only vs native FP32 gather plus kernel. No APC simulation."""
import torch,torch_npu,json,time
from traffic import profiler
from fia_probe import capture
from chunk_probe import case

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
    base=private.bfloat16()
    scratch=torch.empty_like(base[0])
    def steps(mode,shared):
        for i in range(count):
            if mode=='gather':
                if shared:
                    scratch[0].copy_(state[i,0])
                    init=scratch
                else:
                    init=gather_ssm_states(private[i],ids,valid,output_dtype=torch.bfloat16)
            else:
                init=base[i]
            y=torch_npu.npu_chunk_gated_delta_rule(q,k,v,beta=beta,initial_state=init,
                actual_seq_lengths=lens,scale=117.0 if shared else 128**-0.5,g=g)
        return y
    graphs={}
    for mode in ('kernel','gather'):
        for arm in 'AG':
            graph,out=capture(lambda:steps(mode,arm=='G'))
            graph.replay()
            graphs[mode,arm]=(graph,out)
            if arm=='G':
                assert all(torch.equal(a,b) for a,b in zip(graphs[mode,'A'][1],out))
    proc=profiler('gdn320-hbm','0',42)
    with open('gdn320-windows.jsonl','x') as f:
        for mode in ('kernel','gather'):
            for arm in 'AGGA':
                graph=graphs[mode,arm][0]
                graph.replay()
                torch.npu.synchronize()
                start=time.time_ns()
                for i in range(10):
                    graph.replay()
                torch.npu.synchronize()
                end=time.time_ns()
                row=dict(start=start,end=end,arm=arm,prefix=mode,steps=count*10,us=(end-start)/1e3/(count*10))
                print(json.dumps(row),file=f,flush=True)
                print(row,flush=True)
    assert not proc.wait()
if __name__=="__main__":
    main()
