# 910B2 上的整模型公共前缀复用与 MTP 写回实验

2026-12-13 至 14 日，hust-fjj-256GB。原生 A 与组合 B 按 A1、B1、B2、A2 在同一对 910B2 上运行。保留全部测试问题和回退。此目录只提供隔离实验入口，未改变生产 MOD 的默认行为。

**结论**　两轮性能方向一致。QASPER 中 4096 方案覆盖 488/1451 问，合格子集热批请求吞吐提高 7.21%，全量热批提高 2.72%。大幅冷测收益与 KKT 编译长尾相关。GSM8K 热测未通过预设准确率非劣检验，保留为实验候选。

[完整表格与逐轮数据](TABLES.md) · [冻结口径](contract.md) · [逐请求脱敏配对记录](evidence/paired.jsonl.gz) · [汇总及区间](evidence/results.json) · [运行配置与页表样例](evidence/runtime.json) · [输入散列](evidence/manifest.json)

## 两轮合并

每轮有 1451 道 QASPER、1319 道 GSM8K、150 道 MultiFieldQA-en 和固定 32 条 ShareGPT。前两项分别完整测冷和热。净口径每批计一次完整种子生成耗时，分子只算评测请求及其有效输出。时间单位为秒。

| 场景 | 请求/s A → B | 请求变化 | 有效输出 token/s A → B | P95 A → B | P95 变化 |
|---|---|---|---|---|---|
| QASPER 冷 | 1.406 → 2.144 | +52.55% | 45.48 → 69.37 | 6.082 → 1.702 | −72.01% |
| QASPER 热 | 2.560 → 2.630 | +2.72% | 82.10 → 84.85 | 1.632 → 1.606 | −1.55% |
| QASPER 含摘要 | 1.142 → 1.289 | +12.88% | 36.62 → 41.59 | 6.241 → 2.679 | −57.08% |
| GSM8K 冷 | 0.785 → 0.810 | +3.13% | 132.58 → 136.73 | 5.209 → 4.830 | −7.27% |
| GSM8K 热 | 0.883 → 0.926 | +4.91% | 148.06 → 154.01 | 4.468 → 4.345 | −2.73% |
| GSM8K 含训练题种子 | 0.539 → 0.560 | +3.86% | 90.40 → 93.10 | 7.364 → 7.143 | −3.00% |
| MultiFieldQA-en | 0.830 → 1.499 | +80.56% | 17.61 → 31.81 | 11.699 → 3.391 | −71.01% |
| ShareGPT 固定清单 | 0.137 → 0.163 | +19.52% | 128.61 → 154.41 | 33.887 → 31.651 | −6.60% |

对同一版本，为每四问专门生成一条种子比直接冷测慢。热测代表已经有可复用请求的情况。A 和 B 使用同一份种子输入，正常生成至 EOS 或上限，生成内容可能改变。端到端指引擎同步 generate，不含网络、离线分词、外部排队、编译初始化及专用预热。批内首次遇到新形状触发的编译保留在时间中。两组独立进程和独立 Triton 缓存，固定捕获尺寸 2/4/8。长期常驻且所有形状均编译过的服务需要另测。

## 改动来源和因果边界

宿主固定 [vLLM](https://github.com/vLLM-HUST/vllm-hust/tree/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665) 和 [vLLM Ascend](https://github.com/vLLM-HUST/vllm-ascend-hust/tree/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd)，以容器实际提交为准。MOD 起点为 [45238b1](https://github.com/vLLM-HUST/vllm-ascend-fia-shared-prefix/tree/45238b1123ab3da0c98ef0f56e5c8cdaa182e26d/experiments/gdn35/joint)。表中的自研指相对两个宿主提交的项目差分，不主张底层数学方法的首创权。

- 原生部分均保留 APC、CANN FIA、Ascend C 基础 GDN、CausalConv1d、单草稿 MTP、ACL 图和宿主已有融合。A 的 GDN 读回标准矩阵，Q/K 沿用 l2norm_fwd，递推直接调用 npu_recurrent_gated_delta_rule。两组共同观测探针、计时和统计。没有强制 logits、首行复制、掩码 FIA、TND 特例或额外 P 版 RMSNorm。
- T 将 [joint/setup.sh](../joint/setup.sh) 中项目引入的 KKT task_num 动态化。宿主按 NT × B × H 专门化。QASPER 每轮原生 70 个超过 4 秒的冷批和 26 个超过 4 秒的摘要批都与该内核新二进制落盘重合。两轮 A 主进程生成 134、131 份二进制，B 各 1 份。ShareGPT 两轮 A 各 8 批中有 7 批新增二进制，B 均为 0。[时间关联](evidence/jit.json) 不能精确分摊编译用时。
- L 的 [compact.py](compact.py) 从项目低秩写回原型演化。每个 tile 完整写回第一步，只保留草稿的 K、更新向量和衰减，下一轮接受时重建，拒绝时使用基态。2048 对齐边界前后各四个位置写完整草稿，兼容原生对齐复制。记录放在所属 tile 的稠密地址范围内，混合步用 spec_token_indx。仍分配原生容量。
- Q 用 [layout.py](layout.py) 融合 QKV 拆分、布局及 Q/K 归一化。D 为 T+L+Q。R 在 D 上增加 S 机制。B 再打开 GDN 父状态共读。[flags.sh](flags.sh) 固定消融组合，底层五个布尔开关分别控制独立代码路径。16 题单轮消融热批耗时 A 4.716、D 4.597、R 4.032、B 3.984。R → B 的微小变化不足以证明单独共读有稳定整模增益。
- S 来自本项目 rquality 研究路径。[准入](boundary.py) 需要已知四问、含草稿边界的 4097 个连续 token 一致、真实缓存查找返回 4096 且各组第二物理块与同一次种子生成一致。种子单次计算前 4096 位置，使用真实下一 token 处理 MTP 边界。仅在验证分支的协调器副本上调整裁剪。正式每轮减少 QASPER 999424 和 GSM8K 2695168 个目标预填充位置。无预占或跨租户假设只适用于这个隔离引擎。
- [watch.py](watch.py) 校验同父、私有写回槽及复制来源，[patch_kernel.py](patch_kernel.py) 扩展原生 Chunk 算子，四路在算子内读一个父递推矩阵，卷积历史仍按原路径恢复。每轮 122 个 QASPER 和 329 个 GSM8K 批次分别进入 30 层共读。其余请求保留原生缓存查找及预填充，B 的解码优化仍有效。MultiFieldQA-en 第 31 批的第 124、127 号样本共享 7031 token，批内出现一次原生 4096 命中。核对两 rank 的页和源请求后保留，未触发项目共读。

## 正确性和风险

以 [QASPER 官方评测包](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz) 的多参考最大词面 F1、[LongBench QA F1](https://github.com/THUDM/LongBench/blob/main/LongBench/metrics.py)、GSM8K 最后数字正确率及 ShareGPT 对第二轮存档答案的词面 F1 为指标。ShareGPT 另报重复四元组比例。重复试验共同按文档或固定请求批次抽样，5000 次配对 bootstrap。详见 [scoring.py](scoring.py) 和 [summarize.py](summarize.py)。

- QASPER 热 F1 为 27.861 → 27.902，差值 95% 区间 [−0.070,+0.168] 个百分点。两轮热测 322/2902 条记录发生 token 变化，未出现截断。QASPER 为截取论文前部的任务，240/416 篇按模板裁至 4096 公共 token，保留每道问题。
- GSM8K 热准确率 96.058% → 95.982%，每轮少答对一题。差值区间 [−0.682,+0.456] 未排除超过 0.5 个百分点的下降。净吞吐区间 [−0.795%,+10.125%] 也包含零。两组每轮冷测各截断 2 条，热测各 1 条，其余数据集均无截断。全部场景 MTP 接受率区间下界高于 −1 个百分点。
- MultiFieldQA-en 分差 −0.025 个百分点。ShareGPT 代理分差 −0.054 个百分点，仅有 8 个批次，不能替代人工评审。仅在测试分布内评价，不证明线上等价。
- 早期低秩版在 4090-token 输入上出现过一次重复生成至 8192。排查发现稠密矩阵和紧排增量切换有跨 tile 读写重叠风险，不能凭一次异常断定唯一根因。修复后 48 个跨页接受/拒绝与图填充设备用例通过。原四问探针复跑 8 次，输出均为 30/24/37/34 个 token，跨次逐 token 一致。旧版 B 和受影响的消融未计入结果。
- 初次 A1 切换冷热时，批次下标与计时变量同名，修正后从头跑。一次原生重试在 GSM8K 批 323 的验证中 worker 退出，整轮排除。收尾 A2 完整跑完前三套数据，在 ShareGPT 批 2 发生 worker 退出，容器 OOM 计数为 0，底层原因未锁定。前三套数据每进程 2549 条测量记录逐项通过清单校验。所有混跑 ShareGPT 数据排除，独立重启四个进程对全清单做相同顺序和预热。A1 使用已完成的原生轮，早于低秩修复。A 不加载该内核，A1 与 A2 实际 GDN 和 KKT 文件散列可核对。失败进程未伪造结束时间。
- 流量为 100 Hz msprof 双设备带宽积分，三次同一 QASPER 四问，热批两组各 126 输出 token。整批读 456.85 → 292.56 GB，写 138.23 → 7.52 GB，总计下降 49.57%。含种子总计下降 32.44%，冷批仅下降 0.65%。这是整模型窗口，含背景流量，不能推断全数据集或单一算子的流量。[窗口数据](evidence/traffic.json)

## 复现

物理卡 5、6，逻辑卡 0、1，910B2。Python 3.12.13，vLLM 0.23.0+empty，CANN 9.1.0，torch 2.10.0+cpu，Triton 3.5.0，Transformers 5.5.4，tokenizers 0.22.2，NumPy 1.26.4。启动参数以 [main.py](main.py)、[launch.sh](launch.sh) 为准。BF16 TP2，align 2048，正式每组 740 块，冒烟自动分配 773 块，max_model_len 65536，max_num_batched_tokens 10240，并发 4，FULL_DECODE_ONLY，temperature 0，seed 0，max_tokens 8192，ignore_eos False。

[跨轮输出差异](evidence/stability.json)按同组同请求比较。QASPER 热测中，A 与 B 各有 3/1451 个请求跨轮输出不同。需保留逐请求 token 才能重做此检查。

本地只依赖标准库即可从已公开的配对记录复算主要绝对值、变化数和图计数。记录包含首差异零基位置、长度、评价分和计时。完整 token 与原始文本未公开，重新评分需要原数据及模型。

```bash
python3 test_contract.py
python3 recompute.py
python3 tables.py > TABLES.md
```

在匹配的宿主空工作目录中复制本目录的源文件。准备 qasper-test-v0.3.json、[GSM8K train/test.jsonl](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data)、[multifieldqa_en.jsonl](https://huggingface.co/datasets/THUDM/LongBench)，以及 prepare.py 指定位置的模型和 ShareGPT。共享示例只取 GSM8K 训练集，使用训练集末题生成种子。ShareGPT 按文件顺序取符合条件的前 32 条首轮请求。模板和问题选择见 [prepare.py](prepare.py)。归档中的 extra.json 是早期训练示例中间文件，脚本可从原数据重建，已复核 jobs.jsonl 散列完全相同。

```bash
python3 prepare.py
bash build.sh
bash start.sh Bcheck check && touch passed
bash start.sh Asmoke smoke
bash start.sh Bsmoke smoke
bash campaign.sh
python3 export.py
python3 stability.py > evidence/stability.json
python3 jit.py > evidence/jit.json
python3 traffic.py > evidence/traffic.json
python3 recompute.py
python3 tables.py > TABLES.md
```

本次复用已编译的私有算子，目标 .o 的 SHA256 为 810e760f0fb68539a9e68ddd94b08108ee6f4cabb32508488436620dcc05c4b2。脚本需要宿主 CANN 构建目录。仅对历史归档的 A2，导出时用 ARCHIVED_A2=1 检查已知退出记录和全部前三套清单。正常复现不设置此开关。实验目录使用宿主源码的私有副本和符号链接，限定于当前模型、块长、头布局、并发和引擎生命周期，未验证在线多租户与驱逐重入。
