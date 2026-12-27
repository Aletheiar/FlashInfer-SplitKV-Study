# FlashInfer 解码中 GPU 线程块配对机制的建模与调度优化

**[阅读报告 · PDF，10 页](https://aletheiar.github.io/FlashInfer-SplitKV-Study/report.pdf)**　·　[LaTeX 源文件](docs/source/report.tex)　·　[实验与复现说明](experiments/README.md)　·　[原始数据](data/)

**切分相同，为什么执行时间不同？** 九条请求中，最长请求的八个线程块集中在四个 SM 上。只改变后四个头读表的起点，八个块就分散到了八个 SM，延迟下降约 21%。从分配轨迹建立的模型在 71 种留出网格中预测对了全部 821 对配对关系。我们用它预先构造了三种情形，追加同一条短请求分别使延迟下降 16.46%、上升 19.42% 和上升 0.30%。

**长任务分得越散，整批就越快吗？** 当线程块需要排队时，等待可能抵消分散的好处。在八组插桩对照里，两种顺序下的尾段都曾与满段共用 SM。把尾段提前后，8 对轨迹共 96 个尾段观测，其中 94 个自身运行更久，却全部更早结束。第 8 页表 7 给出一对执行轨迹，图 6 单独报告无插桩计时。

我们修改 FlashInfer 的规划器和 CUDA 内核，按有效页数降序排列分段，连续发出同一段在不同头上的任务。在四类共享前缀负载中，计入规划后，按输入配对计算的省时率中位数相对默认版为 28.26%，相对同切分原版为 **5.44%**，相对预调段长的原版为 **1.41%**。最后一组比较中 32 个样本有 8 个变慢。实验限于 RTX 5070 Laptop 单卡 FA2 合成负载。

**先调段长，再改调度会怎样？** 新增的独立实验中，一次规划复用 24 次。对各自相同段长的原版，重排在上限 256 时让耗时增加 **4.68%**，在 512 时却省时 **6.27%**。32 组中有 29 组由减速转为加速。事后按任务表和模型逐组推算，上限 512 时有 9 组的首批满段配对数不变、6 组增加，这 15 组依然全部加速。仅凭配对数无法判断调度优劣。重排 512 相对原版 256 在这批新输入上省 3.41%，与原 32 组留出分开报告。[查看配对对照、预测误差和负例](experiments/followup/README.md)

## 按报告查找

| 页码 | 问题 | 代码 | 数据 |
|---|---|---|---|
| 2–3 | 切分预算何时耗尽？ | [基线](experiments/baseline/) | [基线与追加](data/baseline/) |
| 3–4 | 改变块次序能否消除异常？ | [偏移实验](experiments/placement/) | [计时与轨迹](data/placement/) |
| 5–6 | 不满一排时谁与谁共用 SM？ | [配对模型](experiments/resources/model.py) | [留出检验](data/resources/) |
| 7–8 | 预测何时失效，尾段何时启动？ | [调度策略](experiments/residency/policy.py) · [内核修改](experiments/residency/patch.py) | [补位和排队](data/residency/) |
| 9 | 换成调过参的原版还能快多少？ | [独立评估](experiments/residency/independent.py) | [留出计时](data/residency/validation/) |
| 10 | 段长与重排能否分别优化？ | [补充实验 E1、E2](experiments/followup/) | [独立归档](data/followup/) |

在仓库根目录用 Python 3.10+ 执行 `python -B reproduce.py` 即可离线复核。无需 GPU，结果写入 `build/`。

[MIT](LICENSE) 适用于本项目原创代码。报告、图表、实验数据和第三方材料不在此次代码授权范围内。相关工作见 [FlashInfer 论文](https://arxiv.org/abs/2501.01005) 和报告第 10 页。
