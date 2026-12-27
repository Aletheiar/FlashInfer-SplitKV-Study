# FlashInfer 解码中的 Split-KV 与负载均衡

根目录的 PDF 是这次的 10 页报告。第 7 页给出五段反例，第 8 页是独立的次序预测，第 9 页用改变预热顺序检验模型。源文件/report.tex 是正式稿，title.tex 和同目录图形与之配套。旧稿 long.tex、resource.tex、previous.tex 及其图形留作核验，正文页数不含独立的实验记录。

## 从原始记录复核

在 Windows 将压缩包解压到新目录。使用 Python 3.10 或以上版本，不加 -O，保留文件换行。SHA256SUMS.txt 是交付文件清单，先核验再重画。第一条命令用标准库检查原始记录并重建 CSV，无需 GPU 或网络。第二条命令还会重画矢量图，需 NumPy、Matplotlib、微软雅黑等 Windows 字体。直接用随附图形编译时可跳过第二条。重画会改变部分文件日期及哈希。

```text
python -B reproduce.py
python -B reproduce.py --figures
cd 源文件
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
```

本机 Windows MiKTeX、ctex、宋体、微软雅黑、Arial、Consolas、Times New Roman。报告中数值按原始结果取整，复算不会自动替换正文。课程限制为 PDF 总页数不超过 10 页，随附代码及数据不附在 PDF 末尾。

## 证据索引

| 正文 | 目录及入口 |
|---|---|
| 第 1 至 4 节 | 前期记录、实验。入口为 audit.py 和 verify.py，详见资源版说明.md |
| 第 5 至 6 节 | 资源实验/audit.py。配额和留出定义见资源版补充.md |
| 第 7 节全部偏移 | coupling/cover、trace。audit.py 重建 translation.csv 和各个种子值。图 5 是示意图 |
| 第 7 节墙钟和第 10 节对照 | coupling/test、record。bench.csv 与 bench_seeds.csv。vstock、vopp、vsortedOpp 等均指排序反向相对该列对手的省时。k1stock 指 1K 对原版 |
| 第 8 节图 6 | coupling/cal、hold、gcal、ghold。predict.py、finalcheck.py 计算 pred.csv、general_predictions.csv、general_mae.csv。baselines.py 做常量和打乱次序对照 |
| 第 9 节图 7 | coupling/reverse、turn。revcheck.py、turncheck.py 分别复核。补充的独立干扰读取用 displace 和 discheck.py |
| 更早的单长段、共享与换序实验 | phase、交错实验，顺次参阅长段版说明.md、分段复用版说明.md 和前版运行说明.md。老文档中的页码和表号对应各自的 TeX 版本 |

## 新增 GPU 实验

原机 WSL2、NVIDIA RTX 5070 Laptop、36 SM、32 MiB L2、驱动 621.14。CUDA 12.8、Python 3.10.19、PyTorch 2.10.0+cu128、Triton 3.6.0、FlashInfer 0.7.6.post1。环境搭建及前六节命令在资源版说明.md。需 CUDA_HOME、nvcc、C++ 工具链和足够的空闲显存。检查设备未被其他实验占用后在解压根目录逐条运行。脚本针对这台机器和固定版本，不能假定其他型号有相同配对。

```bash
export FLASHINFER_CUDA_ARCH_LIST=12.0 MAX_JOBS=3 PYTHONDONTWRITEBYTECODE=1
cd coupling
python permissions.py
python cover.py timed run_cover
python cover.py trace run_trace
python engine.py run_pilot
python suites.py record run_record
python suites.py test run_test
python order.py cal run_cal
python order.py hold run_hold
python displace.py run_displace
python reverse.py run_reverse
python turn.py run_turn
python general.py cal run_gcal
python general.py hold run_ghold
```

各输出目录须尚不存在。用另一个解压副本将对应归档替换为新测量，再运行复核。校验包含该设备上的模型断言，换设备反例应另存。各 env.json 记录当时的版本、命令和已有 Python 脚本指纹，raw.jsonl 包含输入重建参数、逐轮计时或块记录。大张量由随机种子重建。源码中 probe.py 依赖专用查询缓冲区，记录版和普通计时版分进程运行。patch.py 和 loader.py 在私有 JIT 缓存生成排序规划器和反向内核，调用已安装的包作为基线，没有写入已安装的 FlashInfer 头文件。

计算边界、失败预测和三种账目口径见补充分析.md。AI 使用范围见正文第 10 页。材料保存在本地，未提交或对外发布。
