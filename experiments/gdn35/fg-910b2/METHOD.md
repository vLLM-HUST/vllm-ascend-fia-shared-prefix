# 实验扩展与复现说明

本次只在 hust-fjj-256GB 物理卡 0、2，容器逻辑卡 0、1 验证。使用 Qwen3.5-35B-A3B 的纯文本 BF16 TP2 配置，单草稿 MTP、原生 APC，最大上下文 65536，temperature=0，seed=0，max_tokens=8192，ignore_eos=False。未启用低秩写回、额外检查点、自研 QKV 归一化或额外 RMSNorm。没有用脚本复制首行构造命中。未做多租户服务认证。

## 使用边界

[环境构建](SETUP.md)固定了两条 main 在本次核查时的 SHA。两者直接组合有接口差异。本次全部使用 MRV1、[相同兼容补丁](evidence/host.patch) 和隔离依赖。补丁处理导入和缓存配置差异、混合缓存子层的 KV 绑定、GDN 实际请求行与填充行、复制接口等。默认 MRV2 未通过本轮验证。原宿主和系统 OPP 均保留。

插件由 vllm.general_plugins 加载，另有扩展包入口及 v0.3 实验清单。验证范围是 wheel 安装、插件加载和实际模型执行。未验证 R11 控制面或在线热切换。安装 wheel 后默认关闭。G 需使用 native/build_fla.py 构建的独立 FLA 目录。单独的 Python wheel 不含 Ascend C 二进制。插件会校验宿主文件和私有算子，初次使用 G 前用不同子状态做毒值自检。私有 ABI 以 117.0 为保留标识，在 O 阶段恢复真实缩放。不要与其他模型、其他缩放规格或外部 KV 传输混用。

独立启动用 bash run.sh A / F / G / FG 中的一个组名，接一个新目录名和 smoke。脚本只在独立进程中设置开关。HUST_FG_ENABLE 为总开关，HUST_FG_FIA 控制共享 FIA，HUST_FG_PLANES 控制捕获期交错视图，HUST_FG_PARENT 控制共读，HUST_FG_ADMISSION 控制调度修正。标准 G 和 FG 同开准入。默认公共段门槛为 32768，最多 4 个私有内核页。实验刻意降低门槛以观察命中和负收益。不要把强制短前缀配置作为默认值。

## 机制和对照

- A 保持宿主原生 TND、原生 GDN 及原生调度。计数钩子在所有组相同。平衡计时在已经加载私有 FLA 的引擎内切换，A 不发送标识，保留原生算子语义。不能将 A 描述为完全未载入实验代码的进程。独立原始 FLA 和未激活标识的对照见早期冒烟记录。
- D 将物理交错的 K/V 槽以两个零拷贝连续视图呈现。原视图为 [12627,128,256]，步幅 [65536,256,1]。映射 p 到 2p，V 视图相对 K 偏移一页，长度为 2N−1。相同的索引变换在捕获和重放均成立，草稿图不改变。保持 TND 和原生因果掩码。跨 ABI 热换曾发生 ACL 任务类型不匹配，因此原生和 D 分两次初始化。D 单请求也可工作，不需要 APC 命中。
- F 在 D 上检查活跃请求、输入 token、实际命中长度、公共物理页、可写页互斥、规格和工作区。只对 2、4、8 路各两个 Q 的完整批次，在一次 BSND 内每层只列一份公共页。Triton 刷新动态页表和掩码，隔离各自后缀和两个推测位置。掩码无法消除无效 KV 中的 NaN。新私有末页必须与调度器的 1152-token 块和 128-token 子页完全对应，且在活跃映射中独占，才清零当前长度之后的无效部分。审计模式逐位检查有效区域、CPU 与设备页表及独立掩码。发生填充、未命中或不能证明归属时回到 D 的 TND。单次 FIA 调用里列一次页不等于 HBM 只读取一次。
- P 修正原生 MambaManager 对旧的、完整对齐且仍固定在缓存池中的同一父块的重复注册。仅对已证明为旧命中的情况避免误标为本步新生产。保留其他生产者等待、哈希检查和预占限制。异盐、外部缓存和不满足条件的请求不申请该豁免。可用 bench/admission_probe.py 验证同一步新生产仍会等待。
- G 在 P 上核对三组 GDN 的真实物理父槽、四个独立子槽和全部 240 个复制描述符。只允许首次消费完整私有后缀的四个新请求。用层名区分共用同一底层地址的不同逻辑层，保留各自卷积历史复制，只跳过递推矩阵复制。Phase 6 Chunk H 核心的两个初态读地址指向同一行，结果仍按子请求写回。为匹配原 ABI，保留四行容量，只转置和填充一行。不是跨层或跨解码步共用已分化的状态。每次命中省去每卡 120 MiB 逻辑复制载荷，物理 HBM 变化另测。
- DG 同开 D 和 G，FG 同开 F 和 G。DP 和 FP 在共享准入 P 下测长前缀，关闭四路共读。Prefill 为 eager，FULL_DECODE_ONLY 的图重放计数来自目标和草稿的 ACL 包装器。

## 复现顺序

在 SETUP.md 的隔离目录下运行。所有输出目录须为新建。下列使用同一源码重建后的通用脚本名。归档保留原实验按编号分开的 wheel。n1 用 wheel10，z1、n2 用 wheel11，长前缀修正版用 wheel12。10 与 11 只在 F 的页尾处理和扩展清单有差异，n1 的 F 和交错视图均关闭。12 在 11 上保留短段测试分支，大形状采用锁页缓冲并异步写入固定设备地址。每个新进程均检查容量和卡占用。

```bash
source env.sh
HUST_FG_AUDIT=1 HUST_FG_MIN_PREFIX=3456 HUST_FG_MAX_PRIVATE=12 BLOCKS=1403 ORDER=FG,F,D,DG bash cycle.sh d5 smoke
BLOCKS=1403 ORDER=A,P,G PROFILE_ORDER=A,P,G PROFILE_SECONDS=90 PROFILE_DEVICES=all bash cycle.sh n1 1
HUST_FG_MIN_PREFIX=3456 HUST_FG_MAX_PRIVATE=12 BLOCKS=1403 ORDER=F,FG,D,DG,DG,D,FG,F PROFILE_ORDER=F,D,FG,DG PROFILE_SECONDS=100 PROFILE_DEVICES=all bash cycle.sh z1 1
BLOCKS=1403 ORDER=G,P,A bash cycle.sh n2 1
python3 bench/validate.py n1/??-* z1/??-* n2/??-*
(cd data && python3 ../bench/all.py)
python3 bench/recompute_model.py n1 z1
python3 bench/recompute_device.py
python3 bench/report.py
BATCH=8 BLOCKS=1100 HUST_FG_MAX_PRIVATE=12 HUST_FG_MIN_PREFIX=32768 ORDER=DP,FP,FP,DP bash cycle.sh l2 long1
(cd data && python3 ../bench/compare.py ../l2/00-DP:../l2/01-FP ../l2/03-DP:../l2/02-FP > ../results/long.jsonl)
```

保留了每次独立 warm 的时间。相同 ABI 内共用捕获结果，每次切换先同步并重置 APC。主计时包含生成、主机调度、正常回退和遇到新形状的即时编译。主计时不包含引擎启动、图捕获、warm、采样器和结果保存。逐请求 TTFT 与完成时间由离线输出处理回调记录，非 HTTP 服务延迟。每轮清单中四个数据集各一簇四问。GSM8K 正式计时为 test 0–3，profiling 与冒烟为 4–7，示例只取 train。质量按 bench/scoring.py 的英文归一化最佳参考 F1、数学答案和 ShareGPT 参考词面 F1 计算，非官方排行榜复现。重复轮次不增加簇数。统计规则见 CONTRACT.md。

原始 HBM 数据库的 bandwidth 单位按本机 CANN 源码为 MiB/s，见 evidence/hbm-units.txt。保留 model-hbm.json 中的历史积分单位 1000 MiB。bench/report.py 和 bench/recompute_model.py 均将结果乘以 1000/1024 转为 GiB。窗口以主机提交和输出完成时间截取，覆盖两卡整机活动，有 10 ms 采样误差。微基准的 copy64 用三行卷积历史，模型使用四行。只用 fla320 表示当前模型的 FLA Phase 6 路径，早期 gdn 标签是其他算子。设备总占用与 PyTorch 分配、预留和峰值分开统计。

原始 token 和回答保留在工作区，分享包不含数据集、模型权重或生成正文。results 的每个 JSONL 提供首差位置、命中、重放、质量和分轮指标。用 bench/pairs.json 确认配对方向。
