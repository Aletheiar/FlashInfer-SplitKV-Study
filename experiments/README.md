# FlashInfer 解码中的 Split-KV 与负载均衡

## 不用显卡，核对报告数据

在本目录运行以下命令。前两项只依赖 Python 3.10 及以上的标准库。

```bash
python model.py
python verify.py
```

- `model.py` 计算四队列模型和分段合并误差，还按 36 个 SM、8 个 KV 头重算自动段长。
- `verify.py` 从原始轮次重算四分位数、中位数、加速比、规划耗时，并检查记录的误差、分段数与自动规划。它不会重新执行 GPU 内核。
- `results/` 是第一轮正式实验，对应 PPT 与报告主表。`repeat/` 是同一随机种子重启程序后的复测。两次使用相同的输入生成方式和策略打乱顺序。
- 每个目录下的 `env.json` 记录软件和显卡信息，`samples.json` 保存每项 21 个执行均时、13 个规划耗时和规划器信息，`summary.csv` 汇总结果。时间以微秒计。报告图 1 可运行同级报告源文件目录中的 `plot.py` 重新生成，需 Matplotlib、NumPy 和微软雅黑。
- `shape` 中的连字符连接四条请求的 K 数，例如 13-1-1-1。含 x 时写成请求数乘以每条长度的 K 数。1K = 1,024 个位置。
- `off` 关闭切分，`auto` 使用 FA2 自身规划，其他数字为固定段长上限（位置数）。`chunk_tokens=0` 说明该配置中未触发切分。`tiles` 是每个 KV 头的工作块数。`speedup` 为同一形状下关闭切分的中位数除以当前中位数。max_abs 与 rmse 对应 FP32 整行参考答案的误差。

## 报告补充实验

- `extra.py` 生成 28 组条件，每个样本含 4 次重放，每次重放 16 个调用，取 31 个样本。排序后取第 9、16、23 项为下四分位数、中位数、上四分位数。各组延迟单位均为微秒。
- `extra/` 中的 fixed 和 rotate 代表固定与轮换 KV 地址，off 和 auto 区分切分策略。轮换池共 256 MiB，各份内容相同。1×4K 用 16 份，4/4/4/4 和 13/1/1/1 用 4 份。轮换减少跨调用复用，未主动清空 L2。
- partial 与 merge 分别对自编 Triton 分段、归约内核独立计时。pipeline 表示连续执行两阶段，输出与 FP32 参考比较，阈值为 0.002。单独阶段没有可与整行输出直接对照的误差值，CSV 对应项留空。合并占比由两个独立中位数计算，仅适用于该实现。
- 最后一组的 plans 字段保存 GPU 与 CPU 元数据两条路径各 101 组三元组，依次为调用线程 CPU 时间、调用墙钟时间、尾部同步等待。总时间为后两项之和。model 保留纯 CPU 复算的 101 个均时，每次取 50 遍平均值。
- `evidence.py` 从四批原始数据推导正文用量。默认的 `verify.py` 复算后与 `evidence.json` 比较，完整目录下还核对报告 TeX 表格和关键正文数字、PPTX 表格、图表缓存、误差线及讲稿。原两轮 max_abs 和 rmse 只存在 CSV 中，离线只能核对记录和阈值。物理峰值 384 GB/s 来自报告文献 [8]。
- 增量实验使用 Triton 3.6.0。新测量存到新目录后，向 verify.py 显式传入目录名可单独验证该批记录，不要求新耗时等于历史结果。

## 共享加载与分页校验

本次重测保存在 `optimization/`。旧的 results、repeat、extra 原样保留。早期 extra 使用整页顺序输入，现有 extra.py 中的 v1 改为请求局部寻址。将两版性能放在同一轮比较时使用 optimization 的记录，避免跨进程、跨轮次计算性能变化。

- `bench.py` 的 paged_inputs 按请求向上取整分配物理页，未使用的尾页槽填入 1000。reference 用页表收集每条请求的有效 KV，截断尾页后计算完整 FP32 注意力。打乱物理页时同步搬移数据，保持逻辑内容一致。
- `extra.py` 的 partial 逐查询头加载。partial_v2 把同组四个头的加载合并，分别保留 FP32 分子、分母和最大值。两个版本使用同一个 merge。FlashInfer 使用 fa2 和 Tensor Core，自编内核沿用逐元素乘法与归约。两者的阶段耗时不能互相代替。
- `optimize.py` 将整页和非整页输入分别按顺序和乱序测试一次，记录页表、尾页和误差到 correctness.json。自编算子的测试段长固定为 256 个位置，库使用自动模式。通过条件是两版分别与 FP32、库输出的最大绝对差均低于 0.002。离线核验检查所记误差及页表约束，重新计算输出需 GPU。
- 四个主形状分别按库的自动段长重测 v1、v2、fa2 整次执行，对 v2 另测分段和合并。13/1/1/1 加入另外五档固定段长，共 35 个计时条件。每轮随机交错，丢弃前 4 轮，保留 31 轮，每轮 4 次重放，每次 16 个调用。samples.json 保存每轮次序、均时、分段记录及编译器资源信息。
- summary.csv 的 cap 单位是位置，tiles 是每个 KV 头的总段数，kv_GBs 仅对完整解码计算。单独计时的 partial 和 merge 两列不填写整行误差或有效 KV 带宽。按样本升序取第 9、16、23 项为 P25、中位数、P75。各阶段占比由独立中位数计算。

## 重跑 GPU 测量

实验机使用 WSL2 Ubuntu 24.04、Python 3.10.19、PyTorch 2.10.0+cu128、FlashInfer 0.7.6.post1、CUDA Toolkit 12.8.1、g++ 13.3，硬件为 36 SM 的 RTX 5070 Laptop GPU。确保有可用的 NVIDIA 驱动、CUDA 12.8 编译工具链和 C++ 编译器。首次运行会 JIT 编译，可能需要几分钟。正式计时排除了首次编译。以下命令用于配置好的 Linux 环境。

```bash
python bench.py --test --out test-once
python bench.py --out rerun
python extra.py --out rerun_extra
python optimize.py --out rerun_opt
python verify.py rerun rerun_extra rerun_opt
```

输出路径需要是新目录。快速测试只运行最偏斜的一组，完整校验需要全部 63 种配置。核对不同 GPU 的记录时，须按实际 SM 数调整 model.py 中 automatic 函数的默认 sms 参数。`_plan_info` 和工作区偏移是指定版本的内部接口，升级 FlashInfer 时应重新核对。两轮结果可能随显卡频率、温度和其他任务改变。

若需要从零配置，在已有 CUDA 12.8 的 Linux Python 3.10 虚拟环境里先安装 CUDA 版 PyTorch 2.10.0，再用 requirements.txt 中的版本安装其余包。使用下面的命令前确认本机环境与驱动兼容。依赖列表记录实测环境中使用的关键包，未在第二台机器上进行全新安装验证。

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
export MAX_JOBS=3
```

## 对照资料

[论文 §2.2、§3.3.1、§4.2](https://arxiv.org/abs/2501.01005) 讲注意力状态与平衡调度。[decode.py](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6.post1/flashinfer/decode.py) 给出参数接口，[scheduler.cuh](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6.post1/include/flashinfer/attention/scheduler.cuh) 中的 PrefillBinarySearchKVChunkSize、PrefillSplitQOKVIndptr 和 PrefillPlanInfo 描述本实验的规划路径。
