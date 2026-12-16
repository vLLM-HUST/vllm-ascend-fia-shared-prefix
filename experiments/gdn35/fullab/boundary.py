"""Single-engine experiment only. One reset, one isolated seed, one reader batch."""
import copy

proof = None
mode = None
arm = None


def route(requested, seed_ids, prompts):
    """Admission for one isolated text-only TP2 engine with a known next batch."""
    if requested not in ("S","P"):
        return requested
    if len(prompts)!=4 or len(seed_ids)<=4098 or len(seed_ids)>6144:
        return "C"
    for p in prompts:
        if not 4098<len(p)<=4608 or p[:4097]!=seed_ids[:4097]:
            return "C"
    if sum(len(p)-4096 for p in prompts)>512:
        return "C"
    return requested


def install():
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    split = Scheduler._mamba_block_aligned_split
    lookup = KVCacheManager.get_computed_blocks

    def aligned(self, request, num_new_tokens, *args, **kw):
        size = split(self, request, num_new_tokens, *args, **kw)
        if mode=="seed" and arm in ("F","S","P") and request.num_computed_tokens==0 and num_new_tokens>4096:
            assert self.use_eagle and self.cache_config.block_size==2048
            return 4096
        if mode == "seed" and request.num_computed_tokens == 2048 and size > 2048:
            assert self.use_eagle and self.cache_config.block_size == 2048
            return 2048
        return size

    def checked(self, request):
        if (request.num_tokens <= 4096 or mode != "hot" or not proof or request.skip_reading_prefix_cache
            or request.num_preemptions or request.num_computed_tokens
            or tuple(request.prompt_token_ids[:4097]) != proof[0]):
            return lookup(self, request)
        candidate = copy.copy(self.coordinator)
        assert candidate.eagle_attn_group_indices
        candidate.eagle_attn_group_indices = set()
        blocks, n = candidate.find_longest_cache_hit(request.block_hashes,4096)
        if n != 4096 or not blocks or any(len(group)<2 for group in blocks) or [group[1].block_id for group in blocks] != proof[1]:
            return lookup(self, request)
        if self.log_stats:
            self.prefix_cache_stats.record(num_tokens=request.num_tokens,num_hits=n,preempted=False)
        return self.create_kv_cache_blocks(blocks),n

    Scheduler._mamba_block_aligned_split = aligned
    KVCacheManager.get_computed_blocks = checked


def authorize(row, prompt):
    global proof
    traces = [[e for e in events if e[0]=="boundary"] for _,events in row["stats"]]
    assert traces[0] == traces[1] and len(traces[0])==1, traces
    _, prev, actual, blocks = traces[0][0]
    assert actual == prompt[4096]
    proof = (tuple(prompt[:4097]),blocks)
    print("BOUNDARY",prev,actual,blocks)
