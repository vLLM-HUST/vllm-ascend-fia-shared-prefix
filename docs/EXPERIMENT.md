# 安装版实验协议

## 证据范围

[MOD 验证结果](../evidence/mod-validation.json) 是通过 Extension Manager 启动的单卡离线实验。旧版脚本的未打包数据保存在 [历史证据](../evidence/historical)。历史吞吐包括冷前缀短输出和共享前缀 QASPER 全量，按各自的生成预算解释。FIA MOD 的 8192-token 输出预算仍需独立测量。8K 单请求桶指上下文长度，涵盖输入和已解码的 KV。

## 安装版测量结果

| 负载 | 样本 | 输出吞吐（token/s） | 端到端 P95（ms） |
| --- | ---: | ---: | ---: |
| 冷前缀，128-token 上限，常规长度分组 | 每臂 16 | 94.04 → 147.18 | 1422.42 → 1425.03 |
| 冷前缀，近 8K 边界组，128-token 上限 | 每臂 13 | 94.44 → 117.25 | 1369.35 → 1293.74 |
| 共享前缀 QASPER 全量，固定 32 token | 每臂 1451 | 465.74 → 487.52 | 362.03 → 350.68 |

对照采用同卡配对运行。第一、二行基线为原生 FIA 图，最后一行基线为多请求共享前缀 FIA 图。全量的 P95 按批次计算，冷前缀 P95 按请求计算。全量 Answer F1 两边均为 7.075%，1451 对输出中有 1 对 token 序列不同。

冷前缀的全部 29 个请求两边都达到 128-token 上限。对每个问题，分别比较安装版与旧版在同一实验臂、同一重复编号下的完整 token ID 序列摘要，原生臂和 MOD 臂都分别匹配 29/29。边界组 13 个请求全部在 KV 长度达到 8193 时，从 MOD 回退到原生 FIA 图。

## 复现

- vLLM `0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665` 与 vLLM Ascend `5cb98caaadeff42b5b62b996e34bb2aaa29d20fd`。
- 一张 Ascend 910B2、CANN 9.1、torch-npu 2.10.0.post4、Qwen3-0.6B BF16，模型目录 `/models/Qwen3-0.6B`。
- Extension Manager `b544e54aa3a684d043d9d4216a1bdf10cbde4087`。QASPER v0.3 测试包 SHA-256 由客户端校验。
- 冷前缀逐个执行单请求，关闭前缀缓存，128-token 上限，EOS 启用。全量共享前缀固定生成 32 token，每篇文档做配对测试，基线为只走多请求共享前缀图的 FIA 策略。

```bash
python3 -m pip install build -r requirements-manager.txt
python3 -m build --wheel
python3 -m pip install dist/vllm_ascend_fia_decode_replay-*.whl
python3 -m unittest discover -s tests -v
python3 -m vllm_ascend_fia_decode_replay.prepare_qasper_replay \
    qasper-test-and-evaluator-v0.3.tgz /models/Qwen3-0.6B prompts.jsonl
ASCEND_RT_VISIBLE_DEVICES=0 bash tests/run_npu_validation.sh \
    prompts.jsonl qasper-test-and-evaluator-v0.3.tgz validation
```

脚本先做动态页表和长度的算子校验，再验证 Manager 发现、启用和计划。冷前缀计数验证零缓存命中、单请求重放和 8193 边界回退。共享前缀全量要求观察两种 MOD 路径并使用发布者的评分器。末尾从 Manager 中分别以 kill switch 和 disable 启动真实 worker，比较两次原生输出。脚本使用输出目录中的独立 Manager 配置。
