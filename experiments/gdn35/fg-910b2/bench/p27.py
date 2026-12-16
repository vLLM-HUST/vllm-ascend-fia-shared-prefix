"""Can an existing native graph task switch safely between TND and BSND?"""
from fia_probe import *
from hust_fg.fia import planes
from hust_fg.prepare import Fixed
def run():
    torch.manual_seed(171)
    b,w,p,d=4,2,27,128
    n=(p+b*6+1)
    rows=[list(range(1,p+1))+list(range(p+1+i*6,p+7+i*6)) for i in range(b)]
    lens=[p*d+672+i for i in range(b)]
    t=torch.tensor(rows,dtype=torch.int32,device="npu")
    l=torch.tensor(lens,dtype=torch.int32,device="npu")
    kv=torch.randn((n,2,d,256),dtype=torch.bfloat16,device="npu")
    k,v=kv.unbind(1)
    kp,vp,mul=planes(k,v)
    assert mul==2 and torch.equal(kp[::2],k) and torch.equal(vp[::2],v)
    q=torch.randn((b*w,8,256),dtype=torch.bfloat16,device="npu")
    causal=torch.triu(torch.ones((2048,2048),device="npu",dtype=torch.bool),diagonal=1)
    common=dict(query=q,key=k,value=v,atten_mask=causal,block_table=t,input_layout="TND",
        block_size=d,actual_seq_lengths=[2,4,6,8],actual_seq_lengths_kv=lens,num_heads=8,
        num_key_value_heads=1,scale=0.0625,sparse_mode=3)
    native=common; common=dict(common,key=kp,value=vp,block_table=t*mul)
    plan=qualify(rows,lens,[None]*b,w,d,12)
    x=Fixed(plan,"npu")
    pages,mask=x.refresh(t,l,mul)
    from hust_fg.fia import Packed
    a,m=Packed(plan,"npu").refresh(t,l)
    print(pages.cpu(),a.cpu(),(mask!=m).sum(),flush=True)
    packed=dict(common,key=kp,value=vp,query=q[None],block_table=pages,atten_mask=mask,input_layout="BSND",
        actual_seq_lengths=[8],actual_seq_lengths_kv=[(p+6*b)*d],sparse_mode=0)
    op=torch_npu.npu_fused_infer_attention_score
    op=torch_npu.npu_fused_infer_attention_score; assert torch.equal(op(**common)[0],op(**native)[0])
    print("err",(op(**packed)[0][0]-op(**common)[0]).abs().max(),flush=True)
    direct=dict(packed,key=k.contiguous(),value=v.contiguous(),block_table=pages//2)
    assert torch.equal(op(**direct)[0],op(**packed)[0])
    ws=max([torch_npu._npu_fused_infer_attention_score_get_max_workspace(**kw)
            for kw in (common,packed)],key=lambda x:x.numel())
    out=torch.empty_like(q)
    lse=torch.empty(1,device=q.device,dtype=q.dtype)
    def launch(kw):
        op.out(**kw,workspace=ws,out=[out.view_as(kw['query']),lse])
    for kw in (common,packed):
        launch(kw)
    print('workspace',ws.shape,flush=True)
    graph=torch.npu.NPUGraph()
    event=torch.npu.ExternalEvent()
    update=torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        stream=torch.npu.current_stream()
        event.wait(stream)
        event.reset(stream)
        torch.npu.graph_task_group_begin(stream)
        launch(common)
        handle=torch.npu.graph_task_group_end(stream)
    for i,kw in enumerate([common,packed,common,packed,packed,common]):
        q.normal_()
        ref=op(**kw)[0].view_as(q)
        graph.replay()
        with torch.npu.stream(update):
            torch.npu.graph_task_update_begin(update,handle)
            launch(kw)
            torch.npu.graph_task_update_end(update)
            event.record(update)
        torch.npu.synchronize()
        err=(ref.float()-out.float()).abs().max().item()
        print(i,kw['input_layout'],err,flush=True)
        assert err==0
if __name__=='__main__':
    run()
