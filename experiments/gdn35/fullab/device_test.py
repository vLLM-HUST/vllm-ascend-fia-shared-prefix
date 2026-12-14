"""Check compact reconstruction and dense transition guard on a real device."""
import torch,torch_npu,compact
torch.npu.set_device(0)
torch.manual_seed(123)
def fresh(*shape):
    return (torch.randn(shape,device="npu")*.05).bfloat16()
for start in (100,2042,2043,2044,2045,2046,2047,2048,2049,2050,2051,2052,4090,4091,4092,4093,4094,4095,4096,4097,4098,4099,4100,4101):
    for accepted in (1,2):
        state=torch.randn((4,16,128,128),device="npu")*.01
        ref=state[0].clone()
        pad=state[2:].clone()
        for step in range(2):
            pos=start if step==0 else start+accepted
            compact.positions=torch.tensor([pos,pos+1,0,0],device="npu")
            q,k,v=fresh(4,8,128),fresh(4,8,128),fresh(4,16,128)
            g=-torch.rand((4,16),device="npu")*.05
            beta=torch.rand_like(g)
            args=dict(query=q,key=k,value=v,g=g,beta=beta,state=state,scale=128**-.5,
                num_accepted_tokens=torch.tensor([1 if step==0 else accepted,1],device="npu",dtype=torch.int32),
                actual_seq_lengths=torch.tensor([0,2,0],device="npu",dtype=torch.int32),
                ssm_state_indices=torch.tensor([0,1,2,3],device="npu",dtype=torch.int32))
            if start>=4090:
                compact.positions=torch.cat((torch.zeros_like(compact.positions),compact.positions))
                args["spec_index"]=torch.arange(4,8,dtype=torch.int32,device="npu")
            out=compact.verify(args)
            states=[]
            for t in range(2):
                key=k[t].float().repeat_interleave(2,0)
                prior=ref*g[t].exp()[:,None,None]
                delta=beta[t,:,None]*(v[t].float()-(prior*key[:,None,:]).sum(-1))
                ref=prior+delta[:,:,None]*key[:,None,:]
                states.append(ref)
                expected=(ref*q[t].float().repeat_interleave(2,0)[:,None,:]).sum(-1)*128**-.5
                assert torch.isfinite(out[t]).all()
                assert (expected-out[t].float()).abs().max()<3e-4
            assert (state[0]-states[0]).abs().max()<2e-5
            if (pos+4)%2048<8:
                assert (state[1]-states[1]).abs().max()<2e-5
            assert torch.equal(pad,state[2:])
            ref=states[accepted-1]
        print("PASS",start,accepted)
