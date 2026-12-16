"""Optional companion for GDN. Keep genuine same-step producers deferred."""
from functools import wraps
import hashlib,os
from pathlib import Path
from collections import Counter

enabled=False
installed=False
events=Counter()
samples=[]
def select(value):
    global enabled
    enabled=value
    events.clear()
    samples.clear()

def install():
    global installed
    if installed:return
    from vllm.v1.core import single_type_kv_cache_manager as api
    if hashlib.sha256(Path(api.__file__).read_bytes()).hexdigest()!="c597acf93a954b941e94f931f18dedcec8f2d8fda5fdf9c84ae5701f123e45af":
        raise RuntimeError("Unqualified Mamba manager")
    cls=api.MambaManager
    add=cls.add_local_computed_blocks
    cache=cls._cache_partial_tail_block
    step=cls.new_step_starts
    @wraps(step)
    def start(self):
        self._fg_parents={}
        return step(self)

    @wraps(add)
    def remember(self,request_id,new_computed_blocks,num_local_computed_tokens,num_external_computed_tokens):
        ret=add(self,request_id,new_computed_blocks,num_local_computed_tokens,num_external_computed_tokens)
        n=num_local_computed_tokens
        if (not enabled or self.block_size!=1152 or self.scheduler_block_size!=1152
            or not n or num_external_computed_tokens or not new_computed_blocks
            or n%self.block_size or self.mamba_cache_mode!='align' or not self.enable_caching):
            return ret
        b=new_computed_blocks[-1]
        key=b.block_hash
        # Only a full immutable page pinned by a prior APC lookup. The
        # manager still checks the salt and requests all exact physical IDs.
        if (not b.is_null and b.ref_cnt>0 and key is not None and b.block_hash_num_tokens==n
            and key not in self.cached_blocks_this_step and hasattr(self,'_fg_parents')
            and self.block_pool.cached_block_hash_to_block.contain(key,b.block_id)):
            self._fg_parents[request_id]=(n,b,key)
            events["old_parent"]+=1
        return ret

    @wraps(cache)
    def register(self,request,num_tokens,retention_interval):
        rid=request.request_id
        old=getattr(self,'_fg_parents',{}).pop(rid,None)
        if not enabled or not old:
            return cache(self,request,num_tokens,retention_interval)
        n,b,key=old
        blocks=self.req_to_blocks[rid]
        col=n//self.block_size-1
        stable=(num_tokens==n and request.num_prompt_tokens>n+2 and not request.num_preemptions
            and not request.cache_salt and not request.mm_features and request.lora_request is None
            and rid not in self._checkpoints and rid not in self._partial_hit_reqs
            and len(blocks)>col+1 and blocks[col] is b and b.ref_cnt>0 and b.block_hash==key
            and not blocks[col+1].is_null and blocks[col+1] is not b
            and key not in self.cached_blocks_this_step)
        observed=cache(self,request,num_tokens,retention_interval)
        if (stable and observed==key and b.block_hash==key and b.block_hash_num_tokens==n
                and key not in self.cached_blocks_this_step
                and self.block_pool.cached_block_hash_to_block.contain(key,b.block_id)):
            # No state was produced here. Keep the native cache entry and
            # prevent a duplicate registration being tagged as a new producer.
            events["old_registration"]+=1
            if len(samples)<12:
                samples.append((self.kv_cache_group_id,n,b.block_id,blocks[col+1].block_id))
            return None
        events["native_registration"]+=1
        return observed
    cls.new_step_starts=start
    cls.add_local_computed_blocks=remember
    cls._cache_partial_tail_block=register
    installed=True
    select(os.getenv("HUST_FG_PARENT")=="1")
