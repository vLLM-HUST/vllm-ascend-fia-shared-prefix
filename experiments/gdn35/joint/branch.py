"""Four independent children of one immutable prefill, two MTP positions."""

import torch
import triton
import triton.language as tl


@triton.jit
def fork(
    S,
    Id,
    Q,
    K,
    V,
    G,
    B,
    Out,
    STRIDE: tl.constexpr,
    H: tl.constexpr,
    DELTA: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    head = pid // (128 // TILE)
    block = pid % (128 // TILE)
    row = tl.arange(0, TILE)
    col = tl.arange(0, 128)
    offsets = head * 16384 + block * TILE * 128 + row[:, None] * 128 + col[None, :]
    parent = tl.load(S + tl.load(Id) * STRIDE + offsets)
    # Each program owns the same tile in all children. No other program
    # reads the tile, even when child zero overwrites its original slot.
    for child in tl.static_range(4):
        state = parent
        for step in tl.static_range(2):
            t = 2 * child + step
            idx = t * H + head
            pos = idx * 128 + block * TILE + row
            qk = (t * (H // 2) + head // 2) * 128 + col
            q = tl.load(Q + qk).to(tl.float32) * 0.08838834764831845
            k = tl.load(K + qk).to(tl.float32)
            v = tl.load(V + pos).to(tl.float32)
            decay = tl.exp(tl.load(G + idx).to(tl.float32))
            prior = state * decay
            delta = tl.load(B + idx).to(tl.float32) * (
                v - tl.sum(prior * k[None, :], 1)
            )
            state = prior + delta[:, None] * k[None, :]
            tl.store(Out + pos, tl.sum(state * q[None, :], 1))
            dst = S + tl.load(Id + t) * STRIDE
            if DELTA and step == 1:
                rec = dst + head * 16384 + block * 256
                tl.store(rec + col, k)
                tl.store(rec + 128 + row, delta)
                tl.store(rec + 128 + TILE, decay)
            else:
                tl.store(dst + offsets, state)


def run(kw, delta):
    s = kw["state"]
    h = s.shape[1]
    assert s.dtype == torch.float32 and s.shape[1:] == (16, 128, 128)
    assert s.stride()[1:] == (16384, 128, 1) and kw["scale"] == 128**-0.5
    args = [kw[k].contiguous() for k in ("query", "key", "value", "g", "beta")]
    assert args[2].shape == (8, 16, 128) and args[0].shape == args[1].shape == (
        8,
        8,
        128,
    )
    out = torch.empty_like(args[2])
    fork[(h * 2,)](
        s, kw["ssm_state_indices"].contiguous(), *args, out, s.stride(0), h, delta, 64
    )
    return out
