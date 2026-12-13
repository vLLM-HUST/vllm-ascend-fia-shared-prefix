import joint
import torch
from vllm_ascend.ascend_forward_context import _EXTRA_CTX

calls = [0, 0]


def replay(entry, alt):
    calls[int(bool(_EXTRA_CTX.is_draft_model))] += 1
    graph, out = alt or (entry.aclgraph, entry.output)
    graph.replay()
    return out


class Switch:
    def graph_stats(self):
        torch.npu.synchronize()
        result = [*calls, sum(joint.hits), len(joint.hits)]
        joint.hits.clear()
        calls[:] = [0, 0]
        return result
