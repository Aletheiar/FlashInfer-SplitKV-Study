# FlashInfer 解码中的 Split-KV 与负载均衡

本版称为“驻留与调度版”。[公开报告](../docs/report.pdf) 是 10 页课程报告，正式稿为 源文件/report.tex，依赖同目录的 title.tex 与图形。第 5 至 7 节检验配对模型和容量边界，第 8 节解释为什么要让部分长段共驻，第 9 节给出调参后的实际比较。“补充分析.md”列出假设、反例、完整口径和原创性判断。前版报告保留为 源文件/coupling.tex，其他旧稿及文档的图号、页码均只适用于相应版本。

## 离线核验和重建

下载整个仓库，保持文件名和换行，进入 study 目录。Python 3.10 以上，无需 GPU 或网络。不要用 -O。可先对照 SHA256SUMS.txt 验证各文件。第一条命令用标准库执行断言并重建 CSV，第二条可选，额外需要 Windows 字体、Matplotlib 和 NumPy。重画会改变图形 PDF 的时间戳。使用原图可直接编译。报告中的数字由实验汇总后写入，新跑数据不会自动替换文字。

```text
python -B reproduce.py
python -B reproduce.py --figures
cd 源文件
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
```

本机编译使用 Windows MiKTeX、ctex、宋体、微软雅黑、Arial、Consolas 和 Times New Roman。

| 位置 | 对应材料 |
|---|---|
| 第 1 至 4 节 | 前期记录、实验；命令见资源版说明.md |
| 第 5 至 6 节 | 资源实验/audit.py、资源版补充.md |
| 第 7 节 | residency/micro、release、refill，核验见 audit.py 的 boundary |
| 第 8 节 | hold、native、remap、arrivals、swap，见 placements.csv、hold_seeds.csv、swapgain.csv |
| 第 9 节 | confirm、validation。confirm_seeds.csv 的 tuned 指本样本事后最好，validation_seeds.csv 的 vs256 指训练集预选。后者为最终检验，见 independent.py |
| 补充历史 | 配对复用版README.md 对应 coupling；长段版说明.md 对应 phase；其余前版文档随包保留 |

## 本轮 GPU 实验

原机为 RTX 5070 Laptop 36 SM，32 MiB L2，Windows 驱动 621.14，WSL2，Python 3.10.19，PyTorch 2.10.0+cu128，CUDA 12.8，Triton 3.6.0，FlashInfer 0.7.6.post1。需 nvcc、C++ 开发工具、CUDA_HOME 和空闲显存。WSL 环境配置见资源版说明.md。脚本依赖固定版本内部接口。切勿在另一款设备上直接套用 36 和 72。请在解压后的项目中启动，以下为 bash 命令。保持相邻 coupling 目录完整。记录版使用额外分配的查询缓冲区，只能按脚本方式启动。

```bash
export FLASHINFER_CUDA_ARCH_LIST=12.0 MAX_JOBS=3 PYTHONDONTWRITEBYTECODE=1
cd residency
python micro.py run_micro
python release.py run_release
python real.py run_refill
python warm.py
python trial.py run_pilot
python fit.py run_fit
python shared.py run_share
python policy.py run_shape
python blind.py run_hold
python positions.py orig run_native
python positions.py alt run_remap
python arrival.py trace run_arrivals
python arrival.py time run_swap
python confirm.py run_confirm
python validate.py run_validation
```

每条命令单独运行，不要并发。run_ 前缀用于隔离原始数据，已存在同名目录时脚本停止。只复测最终比较可直接运行 validate.py。用新测量替代数据时，在另一副本按对应目录名放置，注意本机模型断言可能因硬件或环境变化失败。离线复核原始包不需要再次跑 GPU。脚本在用户 JIT 缓存内创建私有头文件，保留安装包原样。env.json 和 raw.jsonl 记录环境、指纹、参数及样本；张量用种子与生成代码复现。

## 调度器入口

residency/patch.py 是 C++ 规划器与 CUDA 索引修改，loader.py 同进程装载原版和私有版本。confirm.py 的 dispatch 返回是否排序、执行器与固定段长，validate.py 中 compare 的 prepare 是实际切换和计划调用。调度只覆盖本次测量的 FA2、NHD、FP16、无窗口、每行一查询、页长 16、头维 128、每个 KV 头配四个查询头、无图填充规划。主机提供共享长度，0 表示未知或不共享。此为研究原型，不在通用接口上自动探测支持性。测试中预热并捕获执行图，重新规划不重新捕获。

公开版保留全部测量与脚本，去除了提交者信息，将 micro、release 环境记录中的用户主目录写成 ~，重新计算公开文件校验和。AI 实际用途见报告最后一页。
