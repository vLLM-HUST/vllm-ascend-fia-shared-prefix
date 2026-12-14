# Ascend 910B2 CANN FIA 共享前缀 MOD

**Qwen3.5-35B-A3B 双卡实验版 B**　[机制与使用范围](experiments/gdn35/fullab/B.md) · [复现步骤](experiments/gdn35/fullab/README.md) · [逐轮 A/B 数据](experiments/gdn35/fullab/TABLES.md)

在双卡 910B2、原生前缀缓存和单草稿 MTP 下，B 相对原生 A 的 QASPER 全量热缓存请求吞吐提高 2.72%，端到端 P95 降低 1.55%。GSM8K 热缓存准确率尚未通过预设非劣检验。B 由独立实验脚本启动，下方单卡插件的安装命令不会启用它。

Qwen3.5-35B-A3B、TP2 和真实 MTP 的[受控分叉实验](experiments/gdn35/joint/README.md)单独运行。该路径验证 GDN 首步共享父状态、低秩写回和 FIA 公共页映射。多 Q 掩码版出现输出差异，仅保留作消融对照。下文的单卡插件默认行为和兼容范围保持不变。

在 vLLM Ascend 上，让同一纯解码批次里共享前缀的多个 Qwen3 BF16 请求，在每个注意力层共用一次 CANN FIA 调用。逻辑页表集中列出公共页，逐 query 掩码隔离各自的动态后缀。整步图重放读取每步刷新的页表和长度，KV 数据留在宿主分配的物理页中。

这个 MOD 也提供 4K／8K 单请求图，可在关闭前缀缓存时工作。

本仓库采用 [vLLM-HUST Patch Plugin Template](https://github.com/vLLM-HUST/patch-plugin-template) 的独立 wheel、默认关闭、宿主源码指纹、排他资源声明、运行时证据和回退约定。Extension Manager 通过 Manifest 0.3 发现并启用 Bundle；vLLM 通过 `vllm.general_plugins` 加载 worker 钩子。适用范围为单张 910B2、单 rank、单 worker 进程、Qwen3 BF16、128-token KV 页、非推测解码及 `FULL_DECODE_ONLY`。钩子在 Ascend 正常导入 runner 后执行，对不匹配的宿主方法拒绝安装。

[原理和历史对照](docs/DESIGN.md) · [安装版验证与复现](docs/EXPERIMENT.md)

## 安装和启用

在已安装兼容宿主的独立环境中操作。实测 Core 为 `0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665`，Ascend 为 `5cb98caaadeff42b5b62b996e34bb2aaa29d20fd`，torch-npu 为 `2.10.0.post4`。

```bash
python3 -m pip install -r requirements-manager.txt
python3 -m pip install .
export VLLM_HUST_EXT_CONFIG="$PWD/.mod-manager.json"
export VLLM_PLUGINS=ascend
export VLLM_ENABLE_V1_MULTIPROCESSING=0
bundle=org.vllm-hust.ascend-fia-decode-replay
vllm-hust-ext extension validate "$bundle"
vllm-hust-ext extension enable "$bundle"
vllm-hust-ext extension check "$bundle"
vllm-hust-ext run -- python3 -m vllm_ascend_fia_decode_replay.cold_prefix_eos_ab \
    prompts.jsonl qasper-test-and-evaluator-v0.3.tgz cold.json --managed --max-tokens 128 --repeats 1
```

预热复用图之后，可用工作线程控制对象冻结新捕获。发布的 A/B 在计时前预热形状并冻结捕获；常规显式启用允许在首次符合条件时捕获。日志的 `installed` 表示类钩子已安装，`worker_attached` 表示合格 worker 已接入，`runtime_effective` 表示该 worker 已实际提交对应路径的图重放。超过单请求 8K 容量或形状不满足时走原生路径。

## 回退

停止当前进程，运行 `vllm-hust-ext extension disable "$bundle"`，然后用相同命令启动。也可在重启前设置 `VLLM_HUST_FIA_DECODE_REPLAY_KILL_SWITCH=1`，它优先于启用信号。两个开关都在新进程中生效。

```bash
python3 -m unittest discover -s tests -v
```
