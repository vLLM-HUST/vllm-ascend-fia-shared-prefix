"""Opt-in experimental worker for an isolated Qwen3.5-35B-A3B TP2 runner."""

import os

import branch
import compact
import torch
import torch_npu

arm = os.environ["ARM"]
delta = arm in ("C", "D", "E")
shared = arm in ("B", "D", "E")
capture = False
pending = None
step = 0
eligible = False
label = False
used = False
hits = []
graphs = {}
states = []
pages = []
debug = os.getenv("CHECK") == "1"
verified = False


def schedule(o):
    global pending, eligible, label, used, step
    used = False
    n = o.num_scheduled_tokens
    new = o.scheduled_new_reqs
    eligible = (
        pending is not None
        and pending == n.keys()
        and all(v == 2 for v in n.values())
        and all(len(o.scheduled_spec_decode_tokens.get(k, ())) == 1 for k in n)
    )
    step = step + 1 if eligible else 0
    if not eligible:
        pending = None
    label = False
    if len(new) == len(n) == 4 and all(v == 1024 for v in n.values()):
        ids = new[0].prompt_token_ids
        if (
            ids is not None
            and len(ids) == 1024
            and all(
                r.num_computed_tokens == 0 and r.prompt_token_ids == ids for r in new
            )
        ):
            pending = set(n)
            label = True
    if debug and (label or eligible):
        print("FORK schedule", label, eligible, n, flush=True)


def recurrent(**kw):
    if kw.get("num_accepted_tokens") is not None:
        if capture == 1:
            states.append(
                (kw["state"], kw["ssm_state_indices"], kw["num_accepted_tokens"])
            )
            return branch.run(kw, delta)
        if delta:
            return compact.verify(kw)
    return torch.ops._C_ascend.npu_recurrent_gated_delta_rule(**kw)


def attention(layer, query, key, value, metadata):
    k, v, size, table, _ = layer._get_fia_params(key, value, metadata)
    if not pages:
        print(
            "FORK FIA",
            query.shape,
            k.shape,
            size,
            table.shape,
            metadata.seq_lens.shape,
            flush=True,
        )
    assert size in (16, 32, 64, 128, 256, 512) and query.shape == (8, 8, 256)
    assert layer.num_kv_heads == 1 and layer.num_heads == 8
    if capture == 1:
        pages.append((k, v, table, size))
    p = 1024 // size
    # One physical prefix and one private page per child. Both MTP
    # positions see their own causal window only.
    global mask, blocks
    if arm == "E":
        # Only the first verification has a statically known KV length.
        # Native per-request causal reduction, shared physical prefix.
        if blocks is None:
            blocks = torch.cat(
                (table[:1, :p].expand(4, -1), table[:4, p:]), dim=1
            ).contiguous()
            mask = metadata.attn_mask
        result, _ = torch_npu.npu_fused_infer_attention_score(
            query,
            k,
            v,
            input_layout="TND",
            block_size=size,
            atten_mask=mask,
            block_table=blocks,
            actual_seq_lengths=[2, 4, 6, 8],
            actual_seq_lengths_kv=[1026] * 4,
            num_heads=8,
            num_key_value_heads=1,
            scale=layer.scale,
            sparse_mode=3,
        )
        return result, 8
    if blocks is None:
        blocks = torch.cat([table[0, :p], table[:4, p]]).reshape(1, -1).contiguous()
        lane = torch.arange(8, device=query.device, dtype=torch.int32)[:, None]
        x = (
            torch.arange(1024 + 4 * size, device=query.device, dtype=torch.int32)[
                None, :
            ]
            - 1024
        )
        start = (lane // 2) * size
        end = metadata.slot_mapping[:8].to(torch.int32).reshape(8, 1) % size
        mask = ((x >= 0) & ((x < start) | (x > start + end)))[None, None].contiguous()
    result, _ = torch_npu.npu_fused_infer_attention_score(
        query.unsqueeze(0),
        k,
        v,
        input_layout="BSND",
        block_size=size,
        atten_mask=mask,
        block_table=blocks,
        actual_seq_lengths=[8],
        actual_seq_lengths_kv=[1024 + 4 * size],
        num_heads=8,
        num_key_value_heads=1,
        scale=layer.scale,
        sparse_mode=0,
    )
    return result.squeeze(0), 8


def build(entry, wrapper, args, kwargs):
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX

    global capture
    if (
        not shared
        or _EXTRA_CTX.is_draft_model
        or entry.batch_descriptor.num_tokens != 8
    ):
        return
    assert not graphs and not wrapper.enable_enpu
    global blocks
    variants = []
    for phase in (1,) if arm == "E" else (1, 2):
        graph = torch.npu.NPUGraph()
        blocks = None
        capture = phase
        try:
            with torch.npu.graph(graph):
                out = wrapper.runnable(*args, **kwargs)
        finally:
            capture = False
        assert len(pages) == 10 and len(states) == 30
        variants.append((graph, out, blocks, mask))
    graphs[id(entry)] = variants
    print("FORK captured", len(states), len(pages), flush=True)


def select(entry):
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX

    global used, verified
    if not eligible or _EXTRA_CTX.is_draft_model or id(entry) not in graphs:
        return None
    if step * 2 > pages[0][3] or (arm == "E" and step != 1):
        return None
    if not verified and step == 1:
        for state, ids, accepted in states:
            slots = ids.tolist()
            assert (
                len(set(slots)) == 8 and min(slots) >= 0 and max(slots) < len(state)
            ), slots
            assert accepted.tolist() == [1] * 4, accepted
            for idx in slots[2::2]:
                assert torch.equal(state[slots[0]], state[idx]), (
                    slots,
                    idx,
                    (state[slots[0]] - state[idx]).abs().max(),
                )
        for k, v, table, size in pages:
            t = table[:4, : 1024 // size].long()
            for kv in (k, v):
                data = kv[t]
                assert torch.equal(data[0:1].expand_as(data), data)
        verified = True
        print("FORK verified", flush=True)
    used = True
    hits.append(step == 1)
    return graphs[id(entry)][int(step != 1)][:2]
