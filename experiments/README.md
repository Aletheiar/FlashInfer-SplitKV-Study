# 复现与补充分析

## 从原始数据核对报告

在仓库根目录运行。默认只需 Python 3.10 及以上版本的标准库，保留断言和文件换行。

```bash
python -B reproduce.py
```

程序同时复算[第 10 页补充实验](followup/README.md)。新增的校准与测试记录和代码使用[独立校验清单](../data/followup/SHA256SUMS.txt)。原始归档及调度策略不变，旧清单只更新三个分析及绘图脚本。

程序先核验 [校验清单](../data/SHA256SUMS.txt)，再在临时目录中读取观测记录。下列 CSV 都生成在 `build/`，不会改写仓库数据。

| 报告 | 对应原始记录 | 复算输出 |
|---|---|---|
| 表 1–3、图 1–2 | baseline 的 results、threshold，placement 的 validate、track、move | report_tables.csv |
| 表 4–5、图 3–4 | resources 的 track、speed、scan、held、tail_track、tail_speed | holdout.csv、per_seed.csv、summary.csv |
| 表 6、图 5 | residency 的 release、refill | capacity.csv 和终端输出 |
| 表 7、图 6 及前后对照 | residency 的 hold、native、remap、arrivals、swap | hold_seeds.csv、placements.csv、tail_timing.csv、swapgain.csv |
| 表 8–9、图 7 及第 9 页原八个负例 | residency 的 confirm、validation | confirm_seeds.csv、validation_seeds.csv |
| 表 10、重排反转与满段配对反例 | followup 的 calibration、test | [逐种子复算](followup/analyze.py)及终端输出 |

直接编译可在 [docs/source](../docs/source/) 内运行两次 XeLaTeX。若要从数据重画七张图，先安装 NumPy、Matplotlib、MiKTeX 或 TeX Live、ctex 和 Windows 字体（含微软雅黑、宋体、Arial、Consolas、Times New Roman），然后从仓库根目录执行以下命令。

```bash
python -B reproduce.py --figures
cd build/report
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
```

## 如何理解结果

- **第 3 页**表 2 取 validate 内五个种子的 mirror 对照。图 2 加入两边固定 1K 的复算，扫描重叠比例按每条轨迹共同区间除以首入至末退的跨度，再取中位数。同一份记录保留了原始批次的全部条件。
- **第 4 页**在九条请求的 12 轮轨迹中，每轮逐一核对 36 对块的 SM 编号、时间区间与任务表项。终端输出偏移前后访问同一表项的配对数。
- **第 5–6 页**按 [探索过的网格](resources/excluded.csv) 排除 45 个 (S,G) 组合，留出 71 个。每个形状取第一轮统计配对命中数，另检验五轮是否一致。固定间隔的失败预测和定向追加的事前预测分别见 [初始假设](resources/predict1.md) 和 [追加对照](resources/predict3.md)。
- **第 7 页**将动态共享内存作为自变量，使用 CUDA 接口读取每个 SM 的驻留上界。独立微基准和 FA2 插桩分开运行。第 73 块去向的实验比较只缩短一条、缩短两条和不缩短三种条件。未测得 L2 命中率。
- **第 7 页第 6.1 节**比较的是 hold 中同样排序并跨头分发的两个版本（const 为 512，new 为 640）。共享输入上 512 有 9/14 组更快。切分和合并工作量也变了，这一比较单独不能归因到共驻。
- **第 8 页表 7**根据已有的 arrivals 轨迹事后分析。每种共享条件和尾长只有一对轨迹，共八对。按请求号、段号、KV 头号匹配同一尾段，以每次启动中最早的块入口为时间零点。共驻要求同一 SM 且执行区间相交。每个条件的 early 行汇总比 late 运行更久和更早结束的尾段个数。96 是块级配对数，不能当作 96 次独立重复。表中取 prefix=1536、r=384。两种次序的末尾段结束时刻相差 13.632−11.552=2.080 μs，末块结束时刻仅相差 13.632−13.248=0.384 μs。
- **表 6** 等长情况下 20 次并列最早退出。原单选按数组先后破同分，135/147。事后将并列者全部纳入，覆盖 143/147，不能当作同一口径的预测命中率。
- **图 6**的无插桩计时来自 swap，固定切分和机器码，只交换表项 9–11 和 18–20（四个头，对应块号 36–47 和 72–83）。改表不计时。先取每个种子同轮省时率的中位数，再跨七个种子取中位数。
- **第 9 页**的部署规则见 [dispatch](residency/policy.py)。CPU 已知共享长度。头数为 2、4 或 8，切分前有 72–96 个头任务，其中 8–20 个达到共享长度，共享至少 1,024 且达到最长行的 75%，最长行不超过 2,560 时使用 512 和跨头降序，其他情况回退。门槛仅限定本次测试范围。
- 调参集 confirm 对四种形状各测六个共享种子，比较默认和 18 个固定段长，四组都选到 256。独立集 validation 每种形状另取八个种子，检查 24 套不同的 Q、KV 和输出。每样本用 31 轮中位时间算省时率，再跨 32 个样本取中位数。按形状分层有放回重采样 10,000 次。相对 256 的墙钟省时区间为 0.42% 至 3.23%。在 validation_seeds.csv 中筛选 mode=wall、vs256<0 可找到八个负例。脚本按 seed 对齐这八组的事件计时，输出两个计时口径各自的变化中位数。时间以微秒计，wall 覆盖规划、24 次调用和同步，event 为单次 GPU 平均执行时间。

## 在 GPU 上重新测量

原机为 WSL2、RTX 5070 Laptop（36 SM、32 MiB L2）、驱动 621.14、Python 3.10.19、CUDA 12.8、PyTorch 2.10.0+cu128、FlashInfer 0.7.6.post1。需要 nvcc、C++ 工具链、正确配置的 CUDA_HOME 及支持 Green Contexts 的驱动。原型使用 FA2 内部接口及私有 JIT 缓存。其他架构、版本和运行环境可能改变配对规律。

以下命令在同一 Bash 会话从仓库根目录开始。每条 GPU 命令独立启动，按顺序运行。新记录写入独立临时目录，避免覆盖归档。仅复测最终比较，可完成环境准备后直接进入 residency 运行最后一条命令。

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r experiments/requirements.txt
export PYTHONPATH="$PWD/experiments:${PYTHONPATH:-}"
export FLASHINFER_CUDA_ARCH_LIST=12.0 MAX_JOBS=3 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d)
echo "$out"

cd experiments/baseline
python bench.py --out "$out/results"
python threshold.py --out "$out/threshold"

cd ../placement
python validate.py "$out/placement_validate"
python sm.py track "$out/placement_track"
python sm.py move "$out/move"

cd ../resources
python place.py track "$out/track"
python place.py speed "$out/speed"
python scan.py "$out/scan"
python held.py "$out/held"
python tail.py track "$out/tail_track"
python tail.py speed "$out/tail_speed"

cd ../residency
python release.py "$out/release"
python real.py "$out/refill"
python blind.py "$out/hold"
python positions.py orig "$out/native"
python positions.py alt "$out/remap"
python arrival.py trace "$out/arrivals"
python arrival.py time "$out/swap"
python confirm.py "$out/confirm"
python validate.py "$out/validation"
```

每组的 env.json 保留测量当时的命令与脚本指纹。公开代码已合并公共函数、去除未参与正文的实验，部分脚本的路径和哈希随之变化。测量时的原始脚本可按 [归档提交](https://github.com/Aletheiar/FlashInfer-SplitKV-Study/tree/cbde93d3a5941834185a75ca5f3401ed1bb6cf47/study) 核查。离线入口核对的是随报告发布的固定样本，新跑的结果应单独分析。
