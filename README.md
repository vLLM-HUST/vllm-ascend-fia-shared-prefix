# Ascend 910B2 CANN FIA 共享前缀 MOD

## Qwen3.5-35B-A3B 双卡图重放实验

**建议优先验证交错 KV 页映射 D。** 在 910B2 上，D 保留 CANN FIA 的 TND 因果计算，用连续视图和物理页号重映射避免反复搬运交错的 K/V 平面。没有共享前缀的请求也能受益。G 在原生前缀缓存命中时允许已就绪的父块同批准入，首次消费私有后缀时，四个请求在 GDN Chunk Prefill 内共读父状态，独立写回。

本轮使用 BF16、TP2、原生 APC、单草稿 MTP 和 `FULL_DECODE_ONLY`，贪心解码，最多 8192 个输出 token，遇 EOS 停止。QASPER、GSM8K、MultiFieldQA-en 和 ShareGPT 各四个请求，同卡正反序各一轮。下表包含公共前缀种子耗时，排除引擎启动和图预热。**只有 16 个独立请求，结果不能外推到全量。**

| 路径 | 输出 token/s | 请求/s | 端到端 P95 |
|---|---:|---:|---:|
| A 原生路径 | 67.46 | 0.279 | 30.50 秒 |
| D 仅交错页映射 | 101.33 | 0.415 | **18.96 秒** |
| DG 页映射、调度准入与 GDN 共读 | **113.13** | **0.475** | 19.70 秒 |
| FG 在 DG 上增加多请求共享 FIA 掩码 | 106.74 | 0.419 | 20.31 秒 |

在输出逐 token 一致的独立采样窗口，D 相对 A 的双卡 HBM 总流量在 QASPER、GSM8K 分别下降 59.37% 和 73.48%，常驻显存基本不变。单独增加 GDN 共读的端到端收益尚不稳定。共享掩码使两种热批次的吞吐都低于 DG。FG 在冷启动 GSM8K 上的 P95 增加 56.24%，两种热批次的 MTP 接受率降幅均超过 1 个百分点。**本轮未通过预设非劣标准，插件默认关闭。**

双卡实验使用[独立插件和已固定版本的兼容补丁](experiments/gdn35/fg-910b2/SETUP.md)。从仓库根目录安装只会安装下方的单卡插件。双卡实验的 A、D、G、F 标签仅适用于本轮。

[实验结论与源码](experiments/gdn35/fg-910b2/README.md) · [安装和复现](experiments/gdn35/fg-910b2/METHOD.md) · [逐轮结果和 HBM](experiments/gdn35/fg-910b2/DETAILS.md) · [算子实测](experiments/gdn35/fg-910b2/evidence/DEVICE.md)

## Qwen3 单卡插件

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
