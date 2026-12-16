"""Device-only diagnostic for Qwen3.5 TP2 geometry. No fabricated APC hits."""
import json, os, torch, torch_npu
from hust_fg.fia import Packed,qualify

def capture(f):
    for i in range(3):
        f()
    torch.npu.synchronize()
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out=f()
    return graph,out

def timing(graph,steps=150):
    start,end=(torch.npu.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(steps):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)*1000/steps

def run(prefix,width,rows,page=128):
    d="npu"
    p=prefix//page
    stride=2
    # Per-rank tensor geometry. Physical pages are shuffled between replays.
    count=p+rows*stride+1
    k=torch.randn(count,page,256,device=d,dtype=torch.bfloat16)
    v=torch.randn_like(k)
    q=torch.randn(rows*width,8,256,device=d,dtype=k.dtype)
    def mapping():
        ids=(torch.randperm(count-1)+1).tolist()
        return [ids[:p]+ids[p+i*stride:p+i*stride+stride] for i in range(rows)]
    ids=mapping()
    lens=[prefix+130-i*3 for i in range(rows)]
    t=torch.tensor(ids,device=d,dtype=torch.int32)
    lengths=torch.tensor(lens,device=d,dtype=torch.int32)
    causal=torch.triu(torch.ones((2048,2048),device=d,dtype=torch.bool),diagonal=1)
    def native():
        return torch_npu.npu_fused_infer_attention_score(
            q,k,v,input_layout="TND",block_table=t,block_size=page,atten_mask=causal,
            actual_seq_lengths=list(range(width,rows*width+1,width)),actual_seq_lengths_kv=lens,
            num_heads=8,num_key_value_heads=1,scale=1/16,sparse_mode=3)[0]
    pack=Packed(qualify(ids,lens,[None]*rows,width,page),d)
    pages,mask=pack.refresh(t,lengths)
    a,ao=capture(native)
    f,fo=capture(lambda:pack.call(q,k,v,pages,mask))
    def composite():
        ptr,m=pack.refresh(t,lengths)
        return pack.call(q,k,v,ptr,m)
    g,go=capture(composite)
    def compare(x,y):
        diff=(x.float()-y.float()).abs()
        return [diff.max().item(),diff.mean().item(),int((x!=y).sum().item())]
    tests=[]
    for turn in range(3):
        ids=mapping()
        t.copy_(torch.tensor(ids,dtype=t.dtype,device=d))
        pages.copy_(pack.refresh(t,lengths)[0])
        a.replay();f.replay();g.replay()
        original=go.clone()
        errors=compare(ao,go)
        assert compare(fo,go)[0]==0
        # Other requests' private pages may not influence the first lane.
        saved=v[ids[-1][-2]].clone()
        v[ids[-1][-2]].fill_(42)
        g.replay()
        leak=compare(original[:width],go[:width])
        assert leak[0]==0,leak
        v[ids[-1][-2]].copy_(saved)
        tests.append(errors)
    us=[[timing(a),timing(f),timing(g)] for _ in range(3)]
    lens[:]=[prefix+width+3*i for i in range(rows)]
    lengths.copy_(torch.tensor(lens,device=d,dtype=lengths.dtype))
    g.replay()
    print(json.dumps(dict(prefix=prefix,width=width,rows=rows,page=page,
        static=tests,dynamic=compare(native(),go),us=us,peak=torch.npu.max_memory_allocated())),flush=True)

if __name__=="__main__":
    torch.manual_seed(71)
    torch.npu.set_device(int(os.environ.get('RANK','0')))
    for n in (2048,4096,8192):
        for width in (2,1):
            run(n,width,4)
