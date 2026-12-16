"""Instrumentation and opt-in APC fan-out. No state from another request is used."""

import os
import time

import numpy as np
import torch


use_parent=os.environ["PARENT"]=="1"
arm = "C"
detail = False
op = False
log = []
calls = [0, 0, 0, 0, 0]
plan = None
candidate = False
reqs = {}
saved = None


def schedule(o):
    global plan, candidate, reqs, attn_seen, gdn_seen
    global boundary_step
    boundary_step = seed is not None and ((list(o.num_scheduled_tokens.values())==[4096] and len(o.scheduled_new_reqs)==1) or (list(o.num_scheduled_tokens.values()) == [2048] and list(o.scheduled_cached_reqs.num_computed_tokens) == [2048]))
    plan = None
    attn_seen = gdn_seen = False
    n = o.num_scheduled_tokens
    reqs = {r.req_id: r for r in o.scheduled_new_reqs}
    candidate = (arm=="S" or os.environ["PREFIX"]=="0") and len(n) == len(reqs) == 4 and all(
        r.num_computed_tokens == (4096 if arm=="S" else 2048)
        and n[k] > 2
        and n[k] + r.num_computed_tokens == len(r.prompt_token_ids)
        and not o.scheduled_spec_decode_tokens.get(k)
        for k, r in reqs.items()
    )
    if reqs or (detail and any(x > 2 for x in n.values())):
        log.append(
            [
                "schedule",
                list(n.values()),
                [
                    [k, len(r.prompt_token_ids), r.num_computed_tokens, r.block_ids]
                    for k, r in reqs.items()
                ],
            ]
        )
    if detail and o.scheduled_spec_decode_tokens:
        log.append(["draft", list(o.scheduled_spec_decode_tokens)])


def copy(r, b):
    global plan, saved
    if not candidate:
        if detail and b.offset:
            log.append(["other_copy", b.offset, int(b.sizes.np[: b.offset].sum())])
        return
    order = r.input_batch.req_ids
    ids = b.mamba_group_ids
    if len(order) != 4 or not ids or b.offset != 240:
        return
    src = b.src_ptrs.np[:240].reshape(4, 30, 2)
    sizes = b.sizes.np[:240].reshape(4, 30, 2)
    if not (np.all(src == src[:1]) and np.all(sizes[:, :, 1] == 1048576)):
        return
    idx = [r.mamba_state_idx[k] for k in order]
    ctx = r.compilation_config.static_forward_context
    saved = []
    plans = {}
    for gid in ids:
        blocks = [r.requests[k].block_ids[gid] for k in order]
        parents = [x[1 if arm=="S" else 0] for x in blocks]
        dst = [x[i] for x, i in zip(blocks, idx)]
        if len(set(parents)) != 1 or parents[0] in dst or len(set(dst)) != 4:
            return
        group = r.kv_cache_config.kv_cache_groups[gid]
        for name in group.layer_names:
            conv, state = ctx[name].kv_cache
            j = len(saved)
            if detail:
                assert src[0, j, 1] == state[parents[0]].data_ptr()
                assert src[0, j, 0] == conv[parents[0]].data_ptr()
                for i, d in enumerate(dst):
                    assert b.dst_ptrs.np[i * 60 + 2 * j + 1] == state[d].data_ptr()
                    assert b.dst_ptrs.np[i * 60 + 2 * j] == conv[d].data_ptr()
            plans[name] = (parents[0], dst)
            saved.append((name, conv, state))
        log.append(
            [
                "plan",
                gid,
                list(order),
                parents,
                idx,
                dst,
                blocks,
                len(group.layer_names),
            ]
        )
    assert len(plans) == 30
    plan = plans
    log.append(["bytes", int(sizes[:, :, 0].sum()), int(sizes[:, :, 1].sum())])
    if use_parent:
        assert arm!="S" or len({tuple(x.block_ids[0][:2]) for x in reqs.values()})==1
        for buf in (b.src_ptrs, b.dst_ptrs, b.sizes):
            buf.np[:120] = buf.np[:240:2].copy()
        b.offset = 120


def after_copy():
    if detail and plan:
        for name, conv, s in saved:
            parent, dst = plan[name]
            for d in dst:
                if not use_parent:
                    assert torch.equal(s[d], s[parent])
                assert torch.equal(conv[d], conv[parent])
        log.append(["checked_copy", len(saved)])


def initial(name, s, i, h, q):
    global gdn_seen
    if detail and not gdn_seen:
        log.append(["chunk", i.tolist(), h.tolist(), q.tolist()])
        gdn_seen = True
    if plan and use_parent:
        assert len(i) == 4
        parent, dst = plan[name]
        assert s[parent].is_contiguous() and s.dtype == torch.float32
        result = s[parent].view(4,16,8,512)
        if detail:
            assert i.tolist() == dst and all(h.tolist())
            assert result.data_ptr() == s[parent].data_ptr()
        calls[3] += 1
        return result
    return s[i].transpose(-1, -2).contiguous()


def attention(m, t, size):
    global attn_seen
    if t is None:
        return t
    if detail and not attn_seen:
        log.append(["attn", str(m.attn_state), size, t[:4, :34].tolist()])
        attn_seen = True
    return t


def chunk(*args, **kw):
    fn = torch.ops._C_ascend.chunk_gated_delta_rule_fwd_h
    init = kw["initial_state"]
    fused = plan and use_parent
    if fused:
        assert init.shape == (4,16,8,512) and kw["g"].dtype == torch.float32
        assert len(kw["cu_seqlens"]) == 5 and args[0].dtype == torch.bfloat16
        calls[4] += 1
    out = fn(*args, **kw)
    if plan and detail:
        import hashlib
        t=out[0][:,:,32::33] if out[0].size(2)==132 else out[0]
        log.append(["same_h",[(t[:,:,i]!=t[:,:,0]).sum().item() for i in range(1,4)]])
        log.append(["h",hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()])
    if fused and detail:
        ref = fn(*args, **dict(kw, initial_state=init.view(16,128,128).transpose(-1,-2).expand(4,-1,-1,-1).contiguous()))
        checks = [torch.equal(x,y) for x,y in zip(out, ref)]
        log.append(["equal", checks])
        assert all(checks)
    if plan and op and not any(e[0]=="op" for e in log):
        torch.npu.synchronize()
        start=time.time_ns()
        for _ in range(500):
            fn(*args, **kw)
        torch.npu.synchronize()
        log.append(["op",start,time.time_ns(),500])
    return out


def replay(draft, n):
    calls[int(bool(draft))] += 1
    if not draft and n == 8 and active == 3:
        calls[2] += 1


active = 0


def rows(r):
    global active
    active = r.input_batch.num_reqs


class Switch:
    def set_arm(self, a, d=False, o=False, token=None):
        global seed
        seed = token
        global arm, detail, op
        assert a in ("C","S")
        arm, detail, op = a, d, o
        return True

    def stats(self):
        torch.npu.synchronize()
        out = [calls.copy(), log.copy()]
        calls[:] = [0] * 5
        log.clear()
        return out


def recurrent(**kw):
    if kw.get("num_accepted_tokens") is None:
        return torch.ops._C_ascend.npu_recurrent_gated_delta_rule(**kw)
    from compact import verify

    return verify(kw)

seed = None
boundary_step = False

def boundary_token(r,t):
    if not boundary_step:
        return t
    assert len(t)==1 and seed is not None
    req = r.requests[r.input_batch.req_ids[0]]
    assert req.prompt_token_ids[4096] == seed
    nxt = torch.full_like(t,seed)
    log.append(["boundary",t.item(),nxt.item(),[x[1] for x in req.block_ids]])
    return nxt
