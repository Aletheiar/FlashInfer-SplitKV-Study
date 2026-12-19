# FlashInfer 解码中的 Split-KV 与负载均衡

[逐页交互讲解](https://aletheiar.github.io/FlashInfer-SplitKV-Study/) · [四队列调度模拟](https://aletheiar.github.io/FlashInfer-SplitKV-Study/simulator.html) · [实验报告 PDF](docs/report.pdf) · [幻灯片 PDF](docs/slides.pdf) · [下载 PPTX](https://aletheiar.github.io/FlashInfer-SplitKV-Study/slides.pptx) · [演讲稿](speech.md)

同一批四条请求的 KV 总长度固定为 16K。如果其中一条占 13K，把它分给多个线程块能节省多少时间？

在 RTX 5070 Laptop GPU 上，四条请求等长时，自动切分只缩短了约 1% 的延迟。当长度变为 13K、1K、1K、1K 时，单层解码注意力的执行时间从 **268.34 μs 降到 197.05 μs**，缩短 **26.6%**。这项测量排除了规划和首次编译时间，完整模型的生成速度还取决于其他层和服务开销。

## 长度分布怎样影响切分收益

![四条请求总长固定为 16K 时，关闭切分与自动切分的单层执行时间](report/latency.png)

每个柱子表示首轮 21 组计时的中位数，误差线表示第 25 到第 75 百分位。每组计时取 32 次执行的平均值。1K 表示 1,024 个位置。加速比等于关闭切分的中位数除以自动切分的中位数。

| 四条请求的长度（K） | 关闭切分（μs） | 自动切分（μs） | 首轮加速比 | 复测加速比 |
| --- | ---: | ---: | ---: | ---: |
| 4 / 4 / 4 / 4 | 193.52 | 191.65 | 1.01× | 1.00× |
| 7 / 3 / 3 / 3 | 219.06 | 192.08 | 1.14× | 1.15× |
| 10 / 2 / 2 / 2 | 238.33 | 190.19 | 1.25× | 1.28× |
| 13 / 1 / 1 / 1 | 268.34 | 197.05 | 1.36× | 1.41× |

在最后一组请求中，把固定段长上限从 1,024 减到 512，每个 KV 头的段数从 16 增至 32，两轮延迟都没有继续下降。详见报告第 5 页和[首轮数据](experiments/results/summary.csv)、[复测数据](experiments/repeat/summary.csv)。

## 如何查看和复核

- **观察调度**。打开[模拟器](https://aletheiar.github.io/FlashInfer-SplitKV-Study/simulator.html)，改变请求 A 的长度和每段上限，观察最后一个队列的完成时间。四队列模型用于解释分工，图中的时间单位与 GPU 上的微秒没有直接换算关系。
- **离线查看**。下载并解压[仓库 ZIP](https://github.com/Aletheiar/FlashInfer-SplitKV-Study/archive/refs/heads/main.zip)，打开 `docs/index.html`。用左右方向键翻页，点击图片放大。
- **核对数字**。在仓库根目录执行下方命令。Python 3.10 及以上版本即可，无需 GPU 或第三方包。

```bash
cd experiments
python model.py
python verify.py
```

`model.py` 运行教学模型，检查 1,000 组分段合并结果。`verify.py` 读取两轮原始样本，每轮包含 9 种输入形状和 7 种切分策略，复算分位数、加速比及规划耗时，核对分段数和误差范围。

[GPU 复现实验说明](experiments/README.md) 列出了环境、运行命令和数据字段。测试使用 FlashInfer 0.7.6.post1 的 FA2 后端，测量程序见 [bench.py](experiments/bench.py)。

[报告源文件](report/report.tex) 和[绘图脚本](report/plot.py) 位于 `report/`。图表已附在目录内。在安装了 Windows 中文字体和 MiKTeX 的环境中，进入该目录执行 `latexmk -xelatex -interaction=nonstopmode -halt-on-error report.tex` 即可编译。更新数据后，可先用安装了 Matplotlib 和 NumPy 的 Python 环境运行 `python plot.py` 重绘图表。

## 参考资料

论文插图和算法节选来自 Ye 等人的 [FlashInfer 论文](https://arxiv.org/abs/2501.01005)。注意力合并算例参考[《并行计算与算子编程》第 10 讲](https://visionary-laboratory.github.io/parallel-computing-course/lectures/10-flash-attention/)。本项目使用 FlashInfer 提供的[解码接口](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6.post1/flashinfer/decode.py)和[调度器](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6.post1/include/flashinfer/attention/scheduler.cuh)，实验数据来自上述单层测量。
