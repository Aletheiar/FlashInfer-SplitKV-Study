# FlashInfer 解码中的 Split-KV 与负载均衡

**[阅读报告 · PDF，10 页](https://aletheiar.github.io/FlashInfer-SplitKV-Study/report.pdf)**　·　[LaTeX 源文件](docs/source/report.tex)　·　[实验与复现说明](experiments/README.md)　·　[原始数据](data/)

同样多读一个位置，为什么第九条请求让解码慢了 48.3%，第十条却能让它快 12.5%？我们在 RTX 5070 Laptop 上记录 FlashInfer 线程块的去向，分别检验切分、共驻和排队的影响。

在四类共享前缀负载中，按段长排序并跨头发块，计入规划后比默认版省时 **28.26%**。双方都切成 512 时省 **5.44%**。对提前调好的原版省 **1.41%**，32 组中有 8 组更慢。结果限于单卡 FA2 合成负载。

## 按报告查找

| 页码 | 问题 | 代码 | 数据 |
|---|---|---|---|
| 1–2 | 切分预算何时耗尽？ | [基线](experiments/baseline/) | [基线与追加](data/baseline/) |
| 2–4 | 改变块次序能否消除异常？ | [偏移实验](experiments/placement/) | [计时与轨迹](data/placement/) |
| 5–6 | 不满一排时谁与谁共用 SM？ | [配对模型](experiments/resources/model.py) | [留出检验](data/resources/) |
| 7–9 | 预测何时失效，如何改进调度？ | [调度策略](experiments/residency/policy.py) · [内核修改](experiments/residency/patch.py) | [驻留与调度](data/residency/) |

在仓库根目录用 Python 3.10+ 执行 `python -B reproduce.py` 即可离线复核。无需 GPU，结果写入 `build/`。

[MIT](LICENSE) 适用于本项目原创代码。报告、图表、实验数据和第三方材料不在此次代码授权范围内。相关工作见 [FlashInfer 论文](https://arxiv.org/abs/2501.01005) 和报告第 10 页。
