# FlashInfer 解码中的 Split-KV 与负载均衡

[逐页交互讲解](https://aletheiar.github.io/FlashInfer-SplitKV-Study/) · [四队列调度模拟](https://aletheiar.github.io/FlashInfer-SplitKV-Study/simulator.html) · [研究报告 PDF](docs/report.pdf) · [课堂版报告](docs/classroom.pdf) · [幻灯片 PDF](docs/slides.pdf) · [下载 PPTX](https://aletheiar.github.io/FlashInfer-SplitKV-Study/slides.pptx) · [演讲稿](speech.md) · [讲稿 PDF](docs/speech.pdf)

## 第 73 个线程块会去哪？

在一张 36 SM 的 RTX 5070 Laptop 上，给同一批请求追加一个位置，延迟有时增加 48.3%，有时反而降低 12.5%。我们修改 FlashInfer 0.7.6.post1 的 FA2 分页解码路径，记录线程块所在的 SM 和起止时刻，再固定输入、切分和机器码，单独改变任务次序。

[10 页报告](https://aletheiar.github.io/FlashInfer-SplitKV-Study/report.pdf) · [调度器代码](study/residency/patch.py) · [复现说明](study/README.md) · [原始记录](study/residency/validation/raw.jsonl) · [LaTeX](study/源文件/report.tex) · [反例与局限](study/补充分析.md)

**预测在哪里失效？** 每个 SM 能同时容纳 R 个块，整卡最多同时容纳 36R 个。在独立 CUDA 实验中改变动态共享内存，分组模型在容量内预测正确 16,872 / 16,872 个 SM 编号，容量外仅 175 / 5,568。回到 FA2，在 73 个块中仅缩短选定位置的一条请求，147 次里第 73 块都补到了目标 SM。这个规律依赖设备和内核，CUDA 不保证这种分发顺序。

![同一 CUDA 内核在五种驻留容量下的预测命中率](docs/capacity.png)

**为什么不把长段全部分开？** 为了避免两段共用一个 SM，调度器可能把尾段推到首批之后。在换序实验里，这会让它等约 4.3 到 4.7 微秒。共享前缀且尾段长 384 时，让尾段提前发出省时 3.21%。换成独立页，效果明显减弱。[换序实验](study/residency/arrival.py) · [逐种子结果](study/residency/swapgain.csv)

### 新调度器与三种原版配置比较

在 CPU 上按每段页数降序排表，在 GPU 上先发同一段的所有 KV 头。新方案的段长上限为 512。先用四类共享前缀负载各六个种子给原版调参，再换各八个种子。每个样本随机交错 31 轮，墙钟时间含一次规划、24 次注意力调用和同步。

| 原版 FA2 配置 | 墙钟省时中位数 | 95% 分层重采样区间 | 更快的样本 |
|---|---:|---:|---:|
| 自动切分 | 28.26% | 27.64% 至 29.23% | 32/32 |
| 相同切分上限 512 | 5.44% | 4.49% 至 5.95% | 31/32 |
| 独立调参选出的 256 | 1.41% | 0.42% 至 3.23% | 24/32 |

![四类合成负载相对三种原版配置的逐样本省时率，三个面板的纵轴范围不同](docs/validation.png)

与相同切分对照的 768 份输出逐位一致。相对预调版有 8 组更慢。以上为单卡合成负载，调用者已知共享长度，尚未测服务吞吐或对比专用前缀算子。[独立验证脚本](study/residency/validate.py) · [全部 32 组结果](study/residency/validation_seeds.csv)

在仓库根目录执行以下命令可用 Python 3.10 以上版本离线复核，无需 GPU 或第三方包。

```bash
python -B study/reproduce.py
```

## 课堂实验与交互演示

下文页码对应[课堂版报告](docs/classroom.pdf)。六页幻灯片、演讲稿和模拟器沿用课堂展示版本。

同一批四条请求的 KV 总长度固定为 16K。如果其中一条占 13K，把它分给多个线程块能节省多少时间？

[FlashInfer 论文](https://arxiv.org/abs/2501.01005)介绍了 Split-KV 调度与合并。论文图 8 比较不同长度分布下两个库的表现，附录 G.3 比较启用和关闭调度器时的系统延迟。本项目固定请求数和总长度，在 FlashInfer 内对照关闭切分与自动切分，随后用两版自编 Triton 算子测试共享读取的效果。

在 RTX 5070 Laptop GPU 上，四条请求等长时，自动切分只缩短了约 1% 的延迟。当长度变为 13K、1K、1K、1K 时，单层解码注意力的执行时间从 **268.34 μs 降到 197.05 μs**，缩短 **26.6%**。这项测量排除了规划和首次编译时间，完整模型的生成速度还取决于其他层和服务开销。

## 长度分布怎样影响切分收益

![四条请求总长固定为 16K 时，关闭切分与自动切分的单层执行时间](report/latency.png)

每个柱子表示首轮 21 组计时的中位数，误差线表示第 25 到第 75 百分位。每组计时取 4 次重放共 128 次执行的平均值。1K 表示 1,024 个位置。加速比等于关闭切分的中位数除以自动切分的中位数。

| 四条请求的长度（K） | 关闭切分（μs） | 自动切分（μs） | 首轮加速比 | 复测加速比 |
| --- | ---: | ---: | ---: | ---: |
| 4 / 4 / 4 / 4 | 193.52 | 191.65 | 1.01× | 1.00× |
| 7 / 3 / 3 / 3 | 219.06 | 192.08 | 1.14× | 1.15× |
| 10 / 2 / 2 / 2 | 238.33 | 190.19 | 1.25× | 1.28× |
| 13 / 1 / 1 / 1 | 268.34 | 197.05 | 1.36× | 1.41× |

在最后一组请求中，把固定段长上限从 1,024 减到 512，每个 KV 头的段数从 16 增至 32，复测仅多用 0.53 μs，四分位区间重叠。详见报告第 4 页和[首轮数据](experiments/results/summary.csv)、[复测数据](experiments/repeat/summary.csv)。

## 缓存、分段计算与规划

- **缓存复用**。在同一轮测量中把固定地址换为 256 MiB 的轮换池，单条 4K 自动切分的延迟从 16.12 增至 52.10 μs，加速比从 3.23 降至 1.23。一长三短组在轮换时仍达到 1.40 倍。
- **算子实现**。用 Triton 编写分页分段计算与 LSE 合并内核。四组输入的最大绝对误差为 6.10 × 10⁻⁵。合并占两个独立阶段中位数之和的 0.36%–0.65%，仅适用于自编实现。
- **规划开销**。分别测试 GPU 和 CPU 元数据，各记录 101 个样本，将调用线程 CPU 时间、调用墙钟时间和同步等待分开。另测只在主机执行的分段搜索。

[补充实验脚本](experiments/extra.py) · [汇总数据](experiments/extra/summary.csv) · [原始样本](experiments/extra/samples.json) · [离线推导](experiments/evidence.py)

## 四个查询头共享加载有多大收益？

v1 每个查询头独立加载，v2 每组四个查询头共用一次 K、V 加载，分别维护自己的在线状态。两版均用请求内坐标查页表。整页和非整页各配合顺序与乱序页表，共四个用例。两版相对 FP32 参考的最大绝对差为 0.000474。

下表是同一批新测量的中位数，单位为微秒。最后一列为 v2 相对 v1 的耗时变化。

| 请求长度（K） | v1 | v2 | FlashInfer fa2 | 耗时变化 |
| --- | ---: | ---: | ---: | ---: |
| 4/4/4/4 | 376.35 | 388.80 | 193.06 | +3.31% |
| 7/3/3/3 | 444.56 | 425.87 | 195.64 | -4.21% |
| 10/2/2/2 | 348.03 | 351.97 | 190.87 | +1.13% |
| 13/1/1/1 | 384.28 | 364.43 | 190.21 | -5.17% |

一长三短时 31 轮中有 30 轮 v2 更快。等长组的中位耗时上升，两个四分位区间重叠。分段内核每线程的寄存器数从 56 增至 200。共享加载也改变了可并行的实例数，实际显存流量还需硬件计数器确认。

固定一长三短，v2 从 5 段到 32 段的独立合并耗时增加 1.38 μs。归约测量仅描述自编实现，具体比较见报告第 6–7 页。

[优化实验](experiments/optimize.py) · [同轮对照与分段扫描](experiments/optimization/summary.csv) · [分页正确性](experiments/optimization/correctness.json)

## 如何查看和复核

- **观察调度**。打开[模拟器](https://aletheiar.github.io/FlashInfer-SplitKV-Study/simulator.html)，改变请求 A 的长度和每段上限，观察最后一个队列的完成时间。四队列模型用于解释分工，图中的时间单位与 GPU 上的微秒没有直接换算关系。
- **离线查看**。下载并解压[仓库 ZIP](https://github.com/Aletheiar/FlashInfer-SplitKV-Study/archive/refs/heads/main.zip)，打开 `docs/index.html`。用左右方向键翻页，点击图片放大。
- **核对数字**。在仓库根目录执行下方命令。Python 3.10 及以上版本即可，无需 GPU 或第三方包。

```bash
cd experiments
python model.py
python verify.py
```

`model.py` 运行教学模型，检查 1,000 组分段合并结果。`verify.py` 读取主实验与复测样本，每轮包含 9 种输入形状和 7 种切分策略，复算分位数、加速比及规划耗时，核对分段数和误差范围。默认还会检查 28 组补充条件、35 组优化对照和 4 个分页正确性案例、报告表格与核心数值、PPT 图表和讲稿。

[GPU 复现实验说明](experiments/README.md) 列出了环境、运行命令和数据字段。测试使用 FlashInfer 0.7.6.post1 的 FA2 后端，测量程序见 [bench.py](experiments/bench.py)。

[课堂版报告源文件](report/report.tex) 和[绘图脚本](report/plot.py) 位于 `report/`。图表已附在目录内。在安装了 Windows 中文字体和 MiKTeX 的环境中，进入该目录执行 `latexmk -xelatex -interaction=nonstopmode -halt-on-error report.tex` 即可编译。更新数据后，可先用安装了 Matplotlib 和 NumPy 的 Python 环境运行 `python plot.py` 重绘图表。

## 参考资料

论文插图和算法节选来自 Ye 等人的 [FlashInfer 论文](https://arxiv.org/abs/2501.01005)。注意力合并算例参考[《并行计算与算子编程》第 10 讲](https://visionary-laboratory.github.io/parallel-computing-course/lectures/10-flash-attention/)。本项目使用 FlashInfer 提供的[解码接口](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6.post1/flashinfer/decode.py)和[调度器](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6.post1/include/flashinfer/attention/scheduler.cuh)，实验数据来自上述单层测量。

## 许可与引用

[MIT 许可证](LICENSE)适用于本项目原创代码，包括 Python、CUDA 实验脚本和自编调度逻辑。报告、幻灯片、讲稿、图表和实验数据不在本次代码许可范围内。第三方代码、论文插图及其他引用材料保留原有权利和许可，详见 [FlashInfer 项目](https://github.com/flashinfer-ai/flashinfer) 与报告参考资料。复用实验结果时，建议附上本仓库链接、提交版本和对应的原始记录。

The MIT license applies to original code only. Reports, presentations, figures, datasets and third-party materials are excluded. Third-party licenses remain in effect.
