import torch
import triton
import triton.language as tl


@triton.jit
def delta_verify(Q, K, V, G, B, S, Id, Accepted, Lengths, Out,
                 H: tl.constexpr, STRIDE: tl.constexpr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    block = pid % (128 // TILE)
    head = pid // (128 // TILE) % H
    batch = pid // ((128 // TILE) * H)
    # A padded graph row has no tokens and may carry an invalid slot.
    if tl.load(Lengths + batch + 1) == 2:
        base_slot = tl.load(Id + 2 * batch)
        draft_slot = tl.load(Id + 2 * batch + 1)
        accepted = tl.load(Accepted + batch)
        rows = tl.arange(0, TILE)
        cols = tl.arange(0, 128)
        offsets = rows[:, None] * 128 + cols[None, :]
        # Per-tile records avoid races when reusing the previous draft slot.
        base = S + base_slot * STRIDE + head * 16384 + block * TILE * 128
        record = S + draft_slot * STRIDE + head * 16384 + block * 256
        state = tl.load(base + offsets).to(tl.float32)
        if accepted == 2:
            last_k = tl.load(record + cols).to(tl.float32)
            last_delta = tl.load(record + 128 + rows).to(tl.float32)
            last_decay = tl.load(record + 128 + TILE).to(tl.float32)
            state = state * last_decay + last_delta[:, None] * last_k[None, :]
        for i in tl.static_range(2):
            token = batch * 2 + i
            qk = (token * (H // 2) + head // 2) * 128
            idx = token * H + head
            pos = idx * 128 + block * TILE + rows
            q = tl.load(Q + qk + cols).to(tl.float32) * 0.08838834764831845
            k = tl.load(K + qk + cols).to(tl.float32)
            v = tl.load(V + pos).to(tl.float32)
            decay = tl.exp(tl.load(G + idx).to(tl.float32))
            beta = tl.load(B + idx).to(tl.float32)
            prior = state * decay
            delta = beta * (v - tl.sum(prior * k[None, :], 1))
            state = prior + delta[:, None] * k[None, :]
            tl.store(Out + pos, tl.sum(state * q[None, :], 1))
            if i == 0:
                tl.store(base + offsets, state)
            else:
                tl.store(record + cols, k)
                tl.store(record + 128 + rows, delta)
                tl.store(record + 128 + TILE, decay)


def verify(kw, tile=64):
    assert tile in (8, 16, 32, 64)
    state = kw['state']
    v = kw['value']
    tokens, heads, dim = v.shape
    assert dim == 128 and state.shape[1:] == (heads, 128, 128)
    assert state.dtype == torch.float32 and state.stride()[1:] == (16384,128,1)
    assert kw['query'].shape == kw['key'].shape == (tokens, heads // 2, dim)
    assert tokens == 2 * kw['num_accepted_tokens'].numel()
    assert kw['ssm_state_indices'].numel() == tokens
    assert kw['actual_seq_lengths'].numel() == tokens // 2 + 1
    assert kw['scale'] == 128 ** -0.5
    tensors = [kw[name].contiguous() for name in ('query','key','value','g','beta')]
    out = torch.empty_like(tensors[2])
    grid = (tokens // 2 * heads * (128 // tile),)
    delta_verify[grid](*tensors, state, kw['ssm_state_indices'].contiguous(),
                       kw['num_accepted_tokens'].contiguous(), kw['actual_seq_lengths'],
                       out, heads, state.stride(0), tile)
    return out
