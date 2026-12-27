# FlashInfer 解码中 GPU 线程块配对机制的建模与调度优化

**[阅读报告 · PDF，10 页](https://aletheiar.github.io/FlashInfer-SplitKV-Study/report.pdf)**　·　[LaTeX 源文件](docs/source/report.tex)　·　[实验与复现说明](experiments/README.md)　·　[原始数据](data/)

在同一批 56 条请求中，只改变长任务的位置，再追加同一条长度为一的请求，解码延迟可以下降 **16.46%**、上升 **19.42%** 或只变动 **0.30%**。我们用线程块的执行轨迹建立分组模型，预测了 71 种留出网格中全部 821 对共驻关系。超过初始驻留容量后，先释放资源的位置会影响后续块的去向。

在四类共享前缀负载中，按段长排序并跨头发块，计入规划后比默认版省时 **28.26%**。双方都切成 512 时省 **5.44%**。对提前调好的原版省 **1.41%**，32 组中有 8 组更慢。结果限于单卡 FA2 合成负载。

## 按报告查找

| 页码 | 问题 | 代码 | 数据 |
|---|---|---|---|
| 2–3 | 切分预算何时耗尽？ | [基线](experiments/baseline/) | [基线与追加](data/baseline/) |
| 3–4 | 改变块次序能否消除异常？ | [偏移实验](experiments/placement/) | [计时与轨迹](data/placement/) |
| 5–6 | 不满一排时谁与谁共用 SM？ | [配对模型](experiments/resources/model.py) | [留出检验](data/resources/) |
| 7–10 | 预测何时失效，如何改进调度？ | [调度策略](experiments/residency/policy.py) · [内核修改](experiments/residency/patch.py) | [驻留与调度](data/residency/) |

在仓库根目录用 Python 3.10+ 执行 `python -B reproduce.py` 即可离线复核。无需 GPU，结果写入 `build/`。

[MIT](LICENSE) 适用于本项目原创代码。报告、图表、实验数据和第三方材料不在此次代码授权范围内。相关工作见 [FlashInfer 论文](https://arxiv.org/abs/2501.01005) 和报告第 10 页。
