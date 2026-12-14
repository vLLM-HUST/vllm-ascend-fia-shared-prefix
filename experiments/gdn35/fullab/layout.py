import torch
import triton
import triton.language as tl


@triton.jit
def split_norm(X, Q, K, V, T:tl.constexpr, MB:tl.constexpr):
    tile = tl.program_id(0)
    group = tile % 4
    row = (tile // 4) * MB + tl.arange(0,MB)
    token = row // 8
    head = row % 8
    col = tl.arange(0,128)
    addr = (token*4096 + group*1024 + head*128)[:,None] + col[None,:]
    mask = row[:,None] < T*8
    x = tl.load(X+addr,mask,other=0.).to(tl.float32)
    if group < 2:
        norm = tl.rsqrt(tl.sum(x*x,1)+1e-6)
        y = x*norm[:,None]
        dst = row[:,None]*128+col[None,:]
        if group == 0:
            tl.store(Q+dst,y,mask)
        else:
            tl.store(K+dst,y,mask)
    else:
        dst = (token*2048+(group-2)*1024+head*128)[:,None]+col[None,:]
        tl.store(V+dst,x,mask)


def run(x):
    n,c = x.shape
    assert c == 4096 and x.is_contiguous()
    q = x.new_empty((1,n,8,128))
    k = torch.empty_like(q)
    v = x.new_empty((1,n,16,128))
    split_norm[(4*triton.cdiv(n*8,32),)](x,q,k,v,n,32)
    return q,k,v
