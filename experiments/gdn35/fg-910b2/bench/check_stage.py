"""Validate varying suffix and poison stale padding against independent mask generation."""
import numpy as np
import torch,torch_npu
from hust_fg.fia import Prefix,Packed
from hust_fg.prepare import Fixed
rng=np.random.default_rng(12016)
for b,p,s in [(8,378,8),(8,378,9),(8,378,12),(2,378,12),(4,27,6)]:
    plan=Prefix(p,s,128,2,b)
    x=Fixed(plan,'npu')
    y=Packed(plan,'npu')
    for turn in range(3):
        table=rng.integers(1,9000,(b,512),dtype=np.int32)
        table[:,:p]=table[0,:p]
        lengths=rng.integers(2,s*128+1,b,dtype=np.int32)+128*p
        lengths[-1]=128*(p+s)
        a,m=x.stage(table,lengths,2)
        ref,mask=y.refresh(torch.from_numpy(table).npu(),torch.from_numpy(lengths).npu())
        assert torch.equal(ref*2,a) and torch.equal(mask,m)
    print('OK',b,p,s,flush=True)
