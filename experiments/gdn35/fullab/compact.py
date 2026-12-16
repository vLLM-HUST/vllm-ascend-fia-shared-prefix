import torch
import triton
import triton.language as tl


@triton.jit
def delta_verify(Q, K, V, G, B, S, Id, Accepted, Lengths, Out, Positions,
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
        # Native align may copy an accepted draft at the next 2048 boundary.
        # Publish a dense slot in a guard band on both sides of that boundary.
        start = tl.load(Positions + batch * 2).to(tl.int32)
        dense = S + draft_slot * STRIDE + head * 16384 + block * TILE * 128
        # Records must lie entirely inside this tile's own dense address range.
        # A neighbouring tile may still be loading its old dense state.
        record = dense
        state = tl.load(base + offsets).to(tl.float32)
        if accepted == 2:
            if ((start + 2) % 2048) < 8:
                state = tl.load(dense + offsets).to(tl.float32)
            else:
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
            elif ((start + 4) % 2048) < 8:
                tl.store(dense + offsets, state)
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
    pos=positions if kw.get("spec_index") is None else positions.index_select(0,kw["spec_index"])
    delta_verify[grid](*tensors, state, kw['ssm_state_indices'].contiguous(),
                       kw['num_accepted_tokens'].contiguous(), kw['actual_seq_lengths'],
                       out, pos, heads, state.stride(0), tile)
    return out
