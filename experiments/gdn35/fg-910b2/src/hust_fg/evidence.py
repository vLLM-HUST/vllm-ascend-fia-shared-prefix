from collections import Counter
import os
counts=Counter()
samples=[]
def note(name,**data):
    counts[name]+=1
    if counts[name]<=2 and len(samples)<40:
        samples.append(dict(event=name,**data))

class WorkerStats:
    def fg_select(self,arm,minimum,private):
        from . import runtime
        return runtime.switch(arm,minimum,private)

    def fg_stats(self,reset=False):
        import torch
        from . import runtime
        dev=torch.npu.current_device()
        result=dict(pid=os.getpid(),device=dev,counts=dict(counts),samples=samples.copy(),
                    installed=runtime.installed,
                    free_total=torch.npu.mem_get_info(dev),
                    allocated=torch.npu.memory_allocated(dev),reserved=torch.npu.memory_reserved(dev),
                    peak=torch.npu.max_memory_allocated(dev),peak_reserved=torch.npu.max_memory_reserved(dev))
        if reset:
            counts.clear()
            samples.clear()
            torch.npu.reset_peak_memory_stats(dev)
        return result
