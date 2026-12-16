"""Standalone rotating-buffer copy benchmark. Does not assert any real APC hit."""
import torch,torch_npu,json,time
from traffic import profiler
from fia_probe import capture
def main():
    from vllm_ascend.ops.triton.batch_memcpy import batch_memcpy_kernel
    torch.manual_seed(137)
    # NPU-local batch 4, 30 layers. Conv size is the BF16 3 x 4096 test geometry.
    # Copy only, exclude CPU metadata and GDN math from both windows.
    ring=64
    s=torch.randn((ring,30,1048576//4),device='npu')
    conv=torch.randn((ring,30,3*4096),device='npu',dtype=torch.bfloat16)
    dest=torch.empty((ring,4,*s.shape[1:]),device=s.device)
    hist=torch.empty((ring,4,*conv.shape[1:]),device=s.device,dtype=conv.dtype)
    def arrays(i,arm):
        desc=[]
        for j in range(4):
            for h in range(30):
                desc.append((conv[i,h].data_ptr(),hist[i,j,h].data_ptr(),24576))
                if arm=='A':
                    desc.append((s[i,h].data_ptr(),dest[i,j,h].data_ptr(),1048576))
        return tuple(torch.tensor(x,device='npu',dtype=torch.int64) for x in zip(*desc))
    ds={arm:[arrays(i,arm) for i in range(ring)] for arm in 'AG'}
    def bench(arm):
        for args in ds[arm]:
            batch_memcpy_kernel[(args[0].numel(),)](*args,BLOCK_SIZE=8192)
        return hist
    graphs={}
    for arm in 'AG':
        hist.zero_();dest.zero_()
        graphs[arm]=capture(lambda:bench(arm))[0]
        graphs[arm].replay()
        assert torch.equal(hist[:,3],conv)
        if arm=='A':
            assert torch.equal(dest[:,2],s)
        else:
            assert not torch.count_nonzero(dest).item()
    proc=profiler('copy64-hbm','0',38)
    with open('copy64-windows.jsonl','x') as file:
        for arm in 'AGGA':
            g=graphs[arm]
            g.replay()
            torch.npu.synchronize()
            loops=150 if arm=="A" else 4000
            start=time.time_ns()
            for _ in range(loops):
                g.replay()
            torch.npu.synchronize()
            end=time.time_ns()
            rec=dict(start=start,end=end,prefix='copy',steps=loops*ring,arm=arm,us=(end-start)/1e3/(loops*ring))
            print(json.dumps(rec),file=file,flush=True)
            print(rec,flush=True)
    assert not proc.wait()
if __name__=="__main__":
    main()
