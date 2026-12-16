# 910B2 隔离运行说明

本目录是 Qwen3.5-35B-A3B BF16、TP2、单草稿 MTP 的实验扩展。不开启 HUST_FG_ENABLE 时插件不安装钩子。G 的二进制是私有实验 ABI，只能在专用进程中使用。不要替换容器的系统 OPP。

## 版本和目录

- [vLLM-HUST 核心](https://github.com/vLLM-HUST/vllm-hust/tree/bad323ac8c667c8f107ac02f143a5b0441e6155c)放在 $FG/core。git archive 不带版本元数据，实验补写了 vllm/_version.py 的归档版本 0.31.1.dev0+gbad323ac.empty。核心包的原始 git tree 是 60eabffbcb0d99437c17e4a463b6a208385cb6d3。
- [Ascend](https://github.com/vLLM-HUST/vllm-ascend-hust/tree/c21c18abf8e7408e76f917554c0f61443e054e5e) 放在 $FG/asc。此版本 CI 参考核心 c4df37dfcc7f72ca41cd43801a468526ecf99a2b。两个 main 的 API 存在差异。所有对照使用同一份 evidence/host.patch。原始容器核心和 Ascend 分别为 0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665 和 5cb98caaadeff42b5b62b996e34bb2aaa29d20fd。
- 使用容器已有 Python 3.12、aarch64、CANN 9.1.0 与 910B2。Ascend910B1 是编译工具的 A2 目标名。物理卡号由 npu-smi 确认。设备可见顺序为 0、2。不要在已有任务的卡上运行。
- 各 Python 包在隔离目录中安装，继续依赖容器其余系统包。下列命令归纳了构建过程，要求 CANN 环境已加载，并提供完整的 Ascend third_party。catlass 使用 41bf90da655bba3c66d0acd7e00abe33960ecfd6。保留 CANN 的 Python 包路径供 acl.rt 使用。

```bash
export FG=/tmp/fjj-fg-1216
cd "$FG"
source env.sh
python3 -m pip install --target cpu --no-deps torch==2.13.0+cpu --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install --target av --no-deps torchvision==0.28.0+cpu torchaudio==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install --target lib --no-deps torch-npu==2.13.0rc1 triton-ascend==3.6.0 transformers==5.19.0 fastokens==0.2.0
python3 -m pip install --target deps --no-deps tokenizers==0.23.2 xgrammar==0.2.8
python3 -m pip install --target extra --no-deps huggingface-hub==2.7.0
wheel=flash_linear_attention_npu_a2-26.9.1-py3-none-manylinux_2_34_aarch64.whl
curl -fLsS 'https://github.com/flashserve/flash-linear-attention-npu/releases/download/v26.9.1-release/flash_linear_attention_npu_a2-26.9.1-py3-none-manylinux_2_34_aarch64.whl' -o "$wheel"
echo "aefe29fe3f021db45276b289b1f9882f85a34ce1f9900ba94251bda490af4b6e  $wheel" | sha256sum -c -
python3 -m pip install --target extra --no-deps "$wheel"
export CPATH="$FG/asc/csrc/third_party/catlass/include:${CPATH:-}"
(cd asc && python3 setup.py build_py --build-lib ../pybuild && python3 setup.py build_ext --inplace)
mkdir -p compat
cp -a asc/vllm_ascend compat/
(cd compat && patch -p1 < ../evidence/host.patch)
python3 native/build_fla.py
bash install.sh
export PYTHONPATH="$FG/plugin:$FG/compat:$PYTHONPATH"
python3 bench/preflight.py
python3 src/hust_fg/fla.py native
PYTHONPATH="$FG/parent-fla:$PYTHONPATH" python3 src/hust_fg/fla.py shared
python3 bench/ownership.py
```

真机分段构建时先在 asc/csrc/build 恢复 ninja -j6 package，再运行 finish.sh。该脚本只适用于已经生成 .run 的同一源码树。运行前核对 evidence/native-sha.txt 并运行 bench/preflight.py。主线或补丁发生变化需重新检查调用链和指纹，禁止跳过自检。

## 数据与测量

将 QASPER v0.3 test、GSM8K test/train、MultiFieldQA-en 置于 data，ShareGPT 和模型词表按 data/prepare.py 中的只读路径挂载。仅在本地私有目录保存输入文本和生成结果。运行 (cd data && python3 prepare.py && python3 long.py)。将文件哈希与 evidence/manifest.json、evidence/long.txt 比对。常规 QASPER 基准最多取论文开头 4096 token，独立 ShareGPT 请求按原文件顺序取首批满足输入长度区间的 32 条。长负载只用于压力测试。

独立设备测量运行 bench/ 目录的脚本，先退出整模型以免其他 NPU 流量污染采样。用 python3 bench/recompute_device.py 直接读取 evidence 中保存的 SQLite 数据库和窗口。配对复算在 data 下执行 python3 ../bench/compare.py ../A目录:../候选目录，可继续传入多轮路径。快照中的 quality 单位为百分数。重复测量按同一 group 聚合。

## 回退与卸载

关闭 HUST_FG_ENABLE 并移除 parent-fla 和 plugin 的 PYTHONPATH 项，启动全新进程即可恢复宿主路径。FG 实验目录独立于容器默认仓库。若在单独虚拟环境安装了 wheel，使用该环境的 python3 -m pip uninstall hust-fg-910b2。禁止在已有图或在途请求仍存活时热卸载。
