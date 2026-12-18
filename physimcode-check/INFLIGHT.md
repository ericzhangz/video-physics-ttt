# 物理反馈能在同一次生成中改变代码吗？

**9 条 PhySimCode 视频上的结果是，反馈确实改变了 9 次解码偏好，只有 1 次改变了提交的代码，而且这 1 次依赖 BF16 舍入造成的同分。** 目前可以确认生成中的学习和读取路径生效。尚无证据表明这次更新能稳定推翻有明确优势的原选项，或普遍改善物理代码。

[主实验逐条结果](inflight-results/paired.csv) · [输出精度复核](inflight-results/projection.csv) · [弹跳专项检查](inflight-results/ball-control/paired.csv) · [样本 122 原始记录](inflight-results/122.json)

## 先看实际改变的那一行

样本 `122` 对应 `scipy/single_spring/408`。两组都生成了相同的前 70 个 token，包括 `k=4.0` 以及阻尼为 0.0 和 0.5 的两次试探。第 71 个 token 决定最终阻尼的十分位，之后的百分位仍由原解码器自由选择。

~~~diff
- scene = spring(m=1.0, u0=1.037, v0=0.0) + hooke(k=4.0) + drag(b=0.05)
+ scene = spring(m=1.0, u0=1.037, v0=0.0) + hooke(k=4.0) + drag(b=0.55)
~~~

上行为延迟读取，下行为即时读取。下表的时间从该次解码实验开始计，含语言模型预填充，不含最初 8 帧的视觉预编码。`commit` 取自生成器向 streamer 交付已选 token 的时间，是作出选择的上界。实际写入早于该 token 的 logits 读取，本次结果不依赖这个上界的精度。

| 本次生成内的事件 | 毫秒 |
|---|---:|
| 第一个生成 token 提交，源视频时钟开始 | 227.8741 |
| 两次试探已确定，启动仿真 | 1308.0825 |
| 读取前最后一组仿真观测完成，累计 32 帧 | 2646.3430 |
| 第 8 个窗口的快权重发布 | 2646.8920 |
| 第 70 个 token 已提交 | 2910.2658 |
| 输出层为第 71 个 token 读取权重 | 2948.3608 |
| 第 71 个 token 已提交 | 2949.1877 |
| 本次生成结束 | 3059.6485 |
| 延迟组解锁并复算 | 3059.9973 |

第 9 个窗口虽然也在本次生成结束前到达，但晚于第 71 个 token 的读取，因而没有计入其解释。

- **同分问题。** 原生 BF16 对数字 0 和 5 都给出 23.875，贪心解码选择 0。即时读取把 5 对 0 的优势提高到 3.8671。逐条重放完全相同的前缀、核对原始十个 logits 和隐藏状态相关度后，只把最后一层的十个点积放到 FP32 计算，5 原本就领先 0.0243。此时 9 条上两组选择全部一致。这是输出投影敏感性复核，没有把整个模型重跑成 FP32。
- **后续帧的贡献。** 在 `122` 保持读取时的查询不变，来自第 9 至 32 帧的写入对上述差值贡献 2.7693。但只读最初 8 帧对应的写入也会选 5。把查询也截到 8 帧仍选 5。不能声称新增帧是这次改码的必要条件。
- **另一个方向的例子。** `072` 在相同查询下只读前 8 帧权重会选 0，继续写入后选 5，延迟组也选 5。后来的物理反馈可以抵消早期写入引起的偏移。两种前缀截断均由固定记录复算，只解释当前决策。

## 9 条主实验

用 [PhySimCode](https://huggingface.co/datasets/SourajaKundu123/PhySimCode) 三个 SciPy 家族各自按数字排序的第 3、8、13 条，编号见 [cohort.py](cohort.py)。每条视频 80 帧，10 Hz。使用冻结的 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)，每题清空快权重。全部记录包括场景识别错误和未改码的样本。

| 同批生成的条件 | 与延迟组程序不同 | ±20% 命中数 | 全片可见误差均值 ↓ |
|---|---:|---:|---:|
| 即时读取 | 1/9 | 9/60 | 15.8107 |
| 延迟读取 | 基准 | 8/60 | 16.0390 |
| 对调物理分支与代码标签 | 6/9 | 7/60 | 16.4463 |
| 冻结且无写入 | 0/9 | 8/60 | 16.0390 |

分母 60 是九题 [作者参数评测函数](https://github.com/SourajaKundu/PhySimCode/blob/main/eval/eval_parameters.py) 过滤后的全部物理标量，四组各匹配到 36 项。以全部标量为分母可显示覆盖不足。仅按匹配项计，即时与延迟为 9/36 和 8/36。全部差别来自 `122`，该条阻尼绝对误差从 0.6331 降至 0.1331。可见误差为本地缩小至 60×30 后的 RGB 残差均方与相邻帧差分残差均方之和的平方根。程序从零时刻按一套固定参数独立重放。该指标和受限构造器任务均不能当作官方完整代码生成排行榜成绩。

场景判断正确 6/9，三条弹跳均被选成单摆。9 次主实验都生成了同一对试探 0.0 与 0.5，暴露出探索单一的问题。另将**原来的三条弹跳**固定为已知类别，保留其他自由选择与时钟。三条的前两个窗口更新范数均为零，第 3 个窗口结束时首次非零，恢复系数的最终数字改变 0/3。这个事后专项检查只验证仿真接触前后的写入，未并入主结果。

## 在解码器中做了什么

[learner.py](learner.py) 每条视频只调用一次带 KV cache 的 `generate`，批内四行共享源视频、提示、试探记录、时钟和训练窗口。[inflight.py](inflight.py) 用语法约束生成可解析的 Python 构造器。模型选择场景、长度或发射速度或刚度、两个试探数字、最终十分位和百分位。固定其他格式与部分初值，包括单位质量、由首帧红色物体位置初始化摆角或位移、弹跳的 45 度发射角。只在最终阻尼 `b` 或恢复系数 `e` 的十分位读取快权重，十个数字均可选。这个选择早于后续百分位和右括号提交。生成完成后只在受限 AST 解释器内执行 `scene` 表达式。

最初 8 帧进入视觉骨干。从第一个生成 token 开始，独立线程按墙钟每 100 ms 接收一帧。试探写完后，两个仿真器先追到已到达的前缀，再逐帧推进。每 4 个新帧训练一次，不重复扫描旧窗口。解码不等待仿真。后续源帧由快权重的运动查询读入，骨干 KV 保持原样。这里落实的是 Skydive 启发的执行中反馈，尚未接入语音打断、真人编辑或任意 Python 生成。

[fast_weight.py](fast_weight.py) 的 $B\in\mathbb R^{10\times10}$ 取冻结输出头的十个数字向量，先逐行归一化，再用 QR 表示在它们张成的子空间中，保留内积。令 $\Delta e=B_{\rm high}-B_{\rm low}$。从每帧红色目标提取像素质心，减去各自首帧位置。四帧的八个坐标经 $P_j$ 写到第 $j$ 和 $j+1$ 两个相邻时间格，各除以 $\sqrt{2}$。20 个窗口共用 21 格，时间相邻的写入会相互作用。记 $n(x)=x/\max(1,\|x\|_2)$，像素以下差异不会被放大成单位向量。

$$
\Delta z_j=n(P_j(Y_\mathrm{high}-Y_\mathrm{low})),\qquad
r_j=n(P_j(V-(Y_\mathrm{high}+Y_\mathrm{low})/2)).
$$

$V$ 只参与查询。训练只需要两次仿真的视觉差和代码差。每次从 $W_0=0$ 开始，$W\in\mathbb R^{10\times168}$ 有 1,680 个 FP32 元素。对四项匹配差的损失 $\operatorname{softplus}(-\Gamma_j/\tau)$ 做一步精确 SGD。

$$
\Gamma_j=\Delta e^\top W_{j-1}\Delta z_j,\qquad
W_j=W_{j-1}+\frac{\eta}{\tau}\sigma(-\Gamma_j/\tau)\Delta e\,\Delta z_j^\top .
$$

固定 $\tau=1,\ \eta=4$，使初始单位差的写入系数为 2。单元测试覆盖零步长、半倍、原值、双倍和非零初始矩阵。两个仿真前缀完全相同就没有更新。`Snapshot` 保存两份独立更新且逐次相等的即时和延迟矩阵，以及对调标签后的矩阵。每次写入以新快照原子发布，读取者不修改旧快照。

令 $q_p$ 为两次试探数字前的单位化解码隐藏向量之和再归一化，$q_k$ 为当前单位隐藏向量。用相关度把运动查询接到当前解码上下文。这里的视觉桥接是显式设计的，尚未学习通用视频表征。

$$
h_k=(q_p^\top q_k)\,\mathrm{unit}\!\left(\sum_{j\leq \rho(k)} r_j\right),\qquad
\ell_k=\ell_k^0+B W_{\rho(k)}h_k.
$$

$\rho(k)$ 取读取时最新已发布的版本。输出层 hook 直接修改供贪心选择的十个 logits，语法处理器仅限定可选 token。读取前核对四组全部已提交 token、当前隐藏向量和原生数字 logits 完全一致。延迟组照常学习，本次生成结束前只读零矩阵，结束后分别核对决策时快照与最终快照。对调组在每步使用 $-\Delta e$，冻结组一直为零。

## 复核与复现

在 `physimcode-check` 目录执行。只查已提交轨迹时，Python 与 NumPy 即可。

~~~shell
python verify_inflight.py
~~~

[独立复核器](verify_inflight.py) 从二维像素位移、数字矩阵和读取相关度出发，以 NumPy FP64 重新计算各次更新、分支差值、贪心选择和延迟解锁。主实验最大 logits 重算误差为 $9.56\times10^{-7}$。`events` 的 `through` 是累计帧数，`revision` 是该次决定读取的窗口数，`arrivals_ns` 中首 8 个零代表初始化已知帧。`paired.csv` 中 `margin_delta` 是高试探数字相对低试探数字的偏好变化，`new_margin` 只累加第 8 帧后各项对同一查询的贡献。`prefix_w_digit` 固定查询截断写入，`prefix_both_digit` 同时截断写入和查询。

完整运行环境为 Python 3.11、RTX 4060 Laptop 8 GB、CUDA 12.8 版 PyTorch。主实验 PyTorch 峰值分配 4,378 MiB。模型和基准从上游公开地址取得，遵循各自许可。默认模型根目录为 `cache/models`，已有模型可设置 `PSC_MODELS` 指向包含 `Qwen3-VL-2B-Instruct` 的目录。

~~~shell
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-inflight.txt
python fetch.py --small data eval qwen
python -m unittest -v test_inflight
python inflight.py
python inflight.py --ball-control
python verify_inflight.py outputs/inflight --score
python projection_check.py
~~~

`--score` 会额外从视频和两份程序重建位移、核对执行来源，并在解码后单独加载上游评测代码与标签。`projection_check.py` 固定本地刚生成的前缀和读出偏移，逐条验证原始 BF16 投影再做 FP32 复核。实时运行受硬件吞吐影响，截止前收到的窗口数可能变化。重算已归档记录可独立复核本次测量，重新生成的文件只写入 `outputs/inflight`。
