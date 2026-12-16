"""Pack shared pages once. Only populated with validated physical mappings."""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class Prefix:
    common: int
    stride: int
    page: int
    width: int
    rows: int

def planes(k,v):
    """Expose alternating K/V pages as dense views. Index only even pages."""
    if k.shape!=v.shape or k.stride()!=v.stride() or k.dtype!=v.dtype:
        return None
    if k.is_contiguous() and v.is_contiguous():
        return k,v,1
    if k.ndim!=3:
        return None
    n,page,dim=k.shape
    stride=page*dim
    if (tuple(k.stride())!=(stride*2,dim,1) or k.device!=v.device or
        v.data_ptr()-k.data_ptr()!=stride*k.element_size() or
        k.untyped_storage().data_ptr()!=v.untyped_storage().data_ptr()):
        return None
    def expand(x):
        return x.as_strided((2*n-1,page,dim),(stride,dim,1))
    return expand(k),expand(v),2

def qualify(tables, lengths, salts, width, page, max_private=4):
    """CPU-only metadata. IDs belong to one live cache group and epoch."""
    n=len(lengths)
    if width not in (1,2) or n not in (2,4,8) or len(tables)!=n or len(salts)!=n:
        return None
    if len(set(salts))!=1 or page<=0 or min(lengths)<=width:
        return None
    live=[(x+page-1)//page for x in lengths]
    if any(len(t)<m or min(t[:m])<0 for t,m in zip(tables,live)):
        return None
    p=0
    while p<(min(lengths)-width)//page and all(t[p]==tables[0][p] for t in tables):
        p+=1
    if p==0 or max(live)-p>max_private:
        return None
    # Every writable KV page must be private even if prior suffix pages coincide.
    written=[b for row,t in enumerate(tables) for b in t[(lengths[row]-width)//page:live[row]]]
    physical=[b for t,m in zip(tables,live) for b in t[:m]]
    if any(physical.count(b)!=1 for b in written):
        return None
    return Prefix(p,max(live)-p,page,width,n)

class Packed:
    def __init__(self, plan, device):
        self.plan=plan
        p=plan
        self.span=(p.common+p.rows*p.stride)*p.page
        lane=torch.arange(p.rows*p.width,device=device,dtype=torch.int32)[:,None]
        x=torch.arange(self.span,device=device,dtype=torch.int32)[None,:]-p.common*p.page
        start=(lane//p.width)*(p.page*p.stride)
        self.offset=x-start
        self.tail=(x>=0)
        self.invalid=(self.offset<0)&self.tail
        self.lag=p.width-1-lane%p.width
        self.cols=torch.arange(p.stride,device=device,dtype=torch.int32)[None,:]*p.page

    def refresh(self,table,lengths):
        p=self.plan
        after=lengths[:p.rows,None]-p.common*p.page
        live=after.repeat_interleave(p.width,dim=0)-self.lag
        mask=self.invalid | (self.tail & (self.offset>=live))
        suffix=torch.where(self.cols<after,table[:p.rows,p.common:p.common+p.stride],table[0,0:1])
        pages=torch.cat((table[0,:p.common],suffix.flatten())).view(1,-1)
        return pages,mask[None,None]

    def call(self,q,k,v,pages,mask):
        import torch_npu
        return torch_npu.npu_fused_infer_attention_score(
            q.unsqueeze(0),k,v,input_layout="BSND",atten_mask=mask,
            block_table=pages,block_size=self.plan.page,actual_seq_lengths=[q.shape[0]],
            actual_seq_lengths_kv=[self.span],num_heads=q.shape[1],num_key_value_heads=1,
            scale=q.shape[2]**-0.5,sparse_mode=0)[0].squeeze(0)
