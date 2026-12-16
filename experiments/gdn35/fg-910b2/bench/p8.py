"""Device traffic across rotating disjoint page sets. A and F share the same inputs."""
from fia_probe import *
from traffic import profiler
import time
def main():
    page,b,w=128,8,2
    torch.manual_seed(921)
    streams=[]
    for prefix in [16384,49152]:
        p=prefix//page
        # 512 MiB aggregate K/V per geometry.
        loops=512*1024**2//((p+b)*page*256*4)
        ids=torch.randperm(loops*(p+b),dtype=torch.int32,device="npu").view(loops,p+b)
        k=torch.randn((ids.numel(),page,256),device="npu",dtype=torch.bfloat16)
        v=torch.randn_like(k)
        q=torch.randn((b*w,8,256),device=k.device,dtype=k.dtype)
        mask=torch.triu(torch.ones((2048,2048),device=k.device,dtype=torch.bool),diagonal=1)
        lens=[prefix+12+i for i in range(b)]
        lengths=torch.tensor(lens,dtype=torch.int32,device=k.device)
        tables=[torch.cat([x[:p].expand(b,p),x[p:,None]],1).contiguous() for x in ids]
        packed=Packed(qualify(tables[0].tolist(),lens,[None]*b,w,page),k.device)
        private=packed.refresh(tables[0],lengths)[1]
        def operation(arm):
            for t,x in zip(tables,ids):
                if arm=='A':
                    out=torch_npu.npu_fused_infer_attention_score(q,k,v,input_layout="TND",
                        atten_mask=mask,block_table=t,block_size=page,actual_seq_lengths=list(range(2,17,2)),
                        actual_seq_lengths_kv=lens,num_heads=8,num_key_value_heads=1,
                        scale=0.0625,sparse_mode=3)[0]
                else:
                    out=packed.call(q,k,v,x[None],private)
            return out
        ga,a=capture(lambda:operation("A"))
        gf,f=capture(lambda:operation("F"))
        ga.replay();gf.replay()
        assert (a.float()-f.float()).abs().max().item()<0.003
        streams.append((prefix,loops,ga,gf,(k,v,q,ids,mask,tables,private,a,f)))
    proc=profiler('fia8-hbm','0',42)
    with open('fia8-windows.jsonl','x') as file:
        for prefix,loops,ga,gf,_ in streams:
            times=round(9500/loops)
            for arm in "AFFA":
                graph=ga if arm=='A' else gf
                graph.replay()
                torch.npu.synchronize()
                start=time.time_ns()
                for _ in range(times):
                    graph.replay()
                torch.npu.synchronize()
                end=time.time_ns()
                rec=dict(start=start,end=end,prefix=prefix,arm=arm,steps=times*loops,
                         us=(end-start)/1e3/(times*loops),rows=b,width=w)
                print(json.dumps(rec),file=file,flush=True)
                print(rec,flush=True)
    assert proc.wait()==0
if __name__=="__main__":
    main()
