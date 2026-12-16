"""Refresh only the suffix of a fixed-address mask and its page table."""
import torch
import triton
import triton.language as tl

@triton.jit
def _refresh(t,lens,pages,mask,P:tl.constexpr,B:tl.constexpr,W:tl.constexpr,
             S:tl.constexpr,D:tl.constexpr,STRIDE:tl.constexpr,
             TILE:tl.constexpr,PT:tl.constexpr,MUL:tl.constexpr):
    lane=tl.program_id(0)
    row=lane//W
    n=tl.load(lens+row)-P*D
    i=tl.arange(0,TILE)
    local=i-row*S*D
    masked=(local<0)|(local>=n-W+1+lane%W)
    tl.store(mask+lane*(P+B*S)*D+P*D+i,masked,i<B*S*D)
    if lane==0:
        j=tl.arange(0,PT)
        r=tl.maximum(0,(j-P)//S)
        col=tl.where(j<P,j,P+(j-P)%S)
        count=tl.load(lens+r,mask=r<B,other=0)
        value=tl.load(t+r*STRIDE+col,mask=(j<P+B*S)&(col*D<count),other=0)
        safe=tl.load(t)
        tl.store(pages+j,tl.where(col*D<count,value,safe)*MUL,j<P+B*S)

class Fixed:
    def __init__(self,plan,device):
        self.p=plan
        self.pages=torch.empty((1,plan.common+plan.rows*plan.stride),dtype=torch.int32,device=device)
        self.mask=torch.zeros((1,1,plan.rows*plan.width,self.pages.shape[1]*plan.page),
                              dtype=torch.bool,device=device)
    def stage(self,host,lens,multiplier):
        """Large or unseen shapes use pinned staging, without a new UB tile."""
        p=self.p
        cpu=torch.empty(self.pages.shape,dtype=torch.int32,pin_memory=True)
        buf=torch.empty(self.mask.shape,dtype=torch.bool,pin_memory=True)
        pages=cpu.numpy()[0]
        mask=buf.numpy()[0,0]
        prefix=p.common*p.page
        pages[:p.common]=host[0,:p.common]
        pages[p.common:]=host[0,0]
        mask[:,:prefix]=False
        mask[:,prefix:]=True
        for i,n in enumerate(lens):
            tail=int(n)-prefix
            used=(tail+p.page-1)//p.page
            assert p.width<=tail<=p.stride*p.page
            j=p.common+i*p.stride
            pages[j:j+used]=host[i,p.common:p.common+used]
            for w in range(p.width):
                start=j*p.page
                mask[i*p.width+w,start:start+tail-p.width+w+1]=False
        pages*=multiplier
        self.pages.copy_(cpu,non_blocking=True)
        self.mask.copy_(buf,non_blocking=True)
        return self.pages,self.mask
    def refresh(self,table,lengths,multiplier=1):
        p=self.p
        assert table.dtype==lengths.dtype==torch.int32 and table.stride(1)==1 and lengths.is_contiguous()
        assert table.shape[0]>=p.rows and table.shape[1]>=p.common+p.stride
        assert lengths.ndim==1 and lengths.numel()>=p.rows
        _refresh[(p.rows*p.width,)](table,lengths,self.pages,self.mask,p.common,p.rows,
            p.width,p.stride,p.page,table.stride(0),
            triton.next_power_of_2(p.rows*p.stride*p.page),triton.next_power_of_2(self.pages.numel()),multiplier)
        return self.pages,self.mask
