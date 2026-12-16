import torch, torch_npu
from vllm_ascend import vllm_ascend_C
torch.manual_seed(456)
torch.npu.set_device(0)
op=torch.ops._C_ascend.chunk_gated_delta_rule_fwd_h
for lengths in ([17,25,22,23],[2065,2073,2070,2071]):
    n=sum(lengths)
    def x(h):
        return (torch.randn(1,h,n,128,device='npu')*.02).bfloat16()
    k,w,u=x(8),x(16),x(16)
    g=-torch.rand(1,16,n,device='npu')
    states=torch.randn(5,16,128,128,device='npu')
    parent=states[1]
    cu=[0]
    indices=[]
    for i,l in enumerate(lengths):
        cu.append(cu[-1]+l)
        for j in range((l+63)//64):
            indices.extend([i,j])
    def run(s):
        return op(k,w,u,g=g,initial_state=s,output_final_state=True,chunk_size=64,save_new_value=True,cu_seqlens=tuple(cu),chunk_indices=tuple(indices),use_exp2=False,transpose_state_layout=False)
    ref=run(parent.transpose(-1,-2).expand(4,-1,-1,-1).contiguous())
    got=run(parent.view(4,16,8,512))
    for a,b in zip(ref,got):
        print(a.shape,torch.equal(a,b),(a.float()-b.float()).abs().max().item(),flush=True)
        assert torch.equal(a,b)
