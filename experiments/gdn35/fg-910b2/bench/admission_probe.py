"""Native BlockPool plus MambaManager regression. No model metrics here."""
from types import SimpleNamespace as NS
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.kv_cache_interface import MambaSpec
from hust_fg import admission
import torch
admission.install()
def test(on,producer=False,salt=None):
    admission.select(on)
    n=3456
    p=BlockPool(1403,True,1152)
    spec=MambaSpec(block_size=1152,shapes=((3,4096),(16,128,128)),
        dtypes=(torch.bfloat16,torch.float32),mamba_cache_mode="align",num_speculative_blocks=1)
    m=MambaManager(spec,p,enable_caching=True,kv_cache_group_id=1,scheduler_block_size=1152)
    x=NS(request_id="first",block_hashes=[b"a",b"b",b"c"],num_prompt_tokens=4118,
         num_preemptions=0,cache_salt=salt,mm_features=[],lora_request=None,shared_prefix_boundary=0)
    b=p.get_new_blocks(1)[0]
    key=p.cache_partial_block(x,b,n,1,1152)
    m.new_step_starts()
    if producer:m.cached_blocks_this_step.add(key)
    rows=[p.null_block,p.null_block,b]
    m.add_local_computed_blocks("first",rows,n,0)
    m.req_to_blocks["first"].extend(p.get_new_blocks(2))
    m.cache_blocks(x,n,replay_boundaries=())
    count=m.get_num_blocks_to_allocate("second",4119,rows,n,n,4118)
    print(on,producer,salt,count,admission.events)
    assert (count<1403)==bool(on and not producer and not salt)
    assert b.block_hash==key and b.ref_cnt==2
test(False)
test(True)
test(True,True)
test(True,salt='isolated')
