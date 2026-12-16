"""Validate isolated runtime source paths and both visible NPU devices."""
import json, os, time
from pathlib import Path

def main():
    import torch, torch_npu, triton, transformers, vllm, vllm_ascend
    from vllm import LLM
    base = Path(os.environ["FG"])
    print(json.dumps({m.__name__: (m.__file__,getattr(m,"__version__",None))
                      for m in (torch,torch_npu,triton,transformers,vllm,vllm_ascend)}),flush=True)
    assert Path(vllm.__file__).is_relative_to(base/"core")
    assert Path(vllm_ascend.__file__).is_relative_to(base/"compat")
    assert torch.npu.device_count()==2
    for rank in range(2):
        torch.npu.set_device(rank)
        dev=f"npu:{rank}"
        assert "910B2" in torch.npu.get_device_name(rank)
        x=torch.arange(128,device=dev,dtype=torch.bfloat16)
        assert torch.equal((x[:,None] @ torch.eye(1,device=dev,dtype=x.dtype)).flatten(),x)
        print(json.dumps(dict(rank=rank,device=torch.npu.get_device_name(rank),
            mem=torch.npu.mem_get_info(rank),time=time.time())),flush=True)
    from vllm_ascend.ops.gdn import AscendGatedDeltaNetAttention
    print("chunk_probe",AscendGatedDeltaNetAttention._probe_fused_chunk(),flush=True)
if __name__=="__main__":
    main()
