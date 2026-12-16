from fia_probe import *
from hust_fg.prepare import Fixed

def test(prefix,width,b):
    p=prefix//128
    ids=[list(range(1,p+1))+[p+2*i+1,p+2*i+2] for i in range(b)]
    lens=[prefix+131-i for i in range(b)]
    table=torch.tensor(ids,dtype=torch.int32,device="npu")
    lengths=torch.tensor(lens,dtype=torch.int32,device="npu")
    plan=qualify(ids,lens,[None]*b,width,128)
    x=Fixed(plan,"npu")
    ref=Packed(plan,"npu")
    for j in range(3):
        if j==1:
            table.copy_(table.flip(0))
            lengths.sub_(11)
        if j==2:
            lengths.add_(20)
        a,c=x.refresh(table,lengths)
        r,s=ref.refresh(table,lengths)
        assert torch.equal(a,r) and torch.equal(c,s)
    g,_=capture(lambda:x.refresh(table,lengths))
    for _ in range(2):
        lengths.sub_(2)
        g.replay()
        r,s=ref.refresh(table,lengths)
        assert torch.equal(a,r) and torch.equal(c,s)
    print(json.dumps(dict(prefix=prefix,b=b,w=width,prepare_us=[timing(g) for i in range(4)])),flush=True)
if __name__=="__main__":
    for size in (4096,16384,32768):
        for b in (4,8):
            test(size,2,b)
