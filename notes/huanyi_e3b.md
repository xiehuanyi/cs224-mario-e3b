# Huanyi Xie — E3B core 和 GPU 训练管线

面试时可以先用这一句：

> 我实现的是 Henaff et al. (NeurIPS 2022) 的 E3B 本体：独立的逆动力学模型、椭圆 episodic bonus、以及 Sherman–Morrison 的 rank-1 更新。然后把它接到课程的 off-policy Double DQN 上，做成 16 个环境的 GPU 训练管线。评估端不加任何 E3B，checkpoint 和原来的 `verify.py` 兼容。

对应代码：`e3b.py`（公式、IDM、bonus、单位测试），`vec_experiment.py`（把这个模块接进并行训练）。后面的 L2 / β 退火 / 解耦 Q 是 An 的设计变体，奖励和评估诊断是 Xinyu 的，环境线程和集群调度是 Yanbo 的。那些变体都跑在这套核心上面。

## 和原文相同的部分

这些不要说成我们的发明。

1. **独立 IDM。** 编码器 \(\phi(s)\in\mathbb{R}^{128}\) 不和 Q 网络共享。损失只预测这一步的动作：

   \[
   \mathcal{L}_{\mathrm{IDM}}=-\log P(a_t\mid \phi(s_t),\phi(s_{t+1}))
   \]

   这样 \(\phi\) 会留下可控的东西（马里奥在哪、管子、坑），丢掉计时器、云、金币闪光这种和动作无关的像素。

2. **椭圆 bonus，没有开方。** 原文 Equation 1：

   \[
   b(s_{t+1})=\phi(s_{t+1})^\top C_t^{-1}\phi(s_{t+1}),
   \qquad
   C_{t+1}=C_t+\phi\phi^\top,\quad C_0=\lambda I
   \]

   one-hot 时它精确变成 \(1/(N_e(s)+\lambda)\)，不是 \(1/\sqrt{N}\)。单位测试对过这件事。

3. **Sherman–Morrison，\(O(d^3)\) 矩阵求逆改成 \(O(d^2)\)。** \(u=C^{-1}\phi\)，bonus \(b=\phi^\top u\) 反正要算，更新就是

   \[
   C^{-1}\leftarrow C^{-1}-\frac{uu^\top}{1+b}
   \]

   16 个环境合成一次 `torch.bmm`，不是每个环境各求一次逆。

4. **Episode 结束把 \(C^{-1}\) 清回 \(\lambda^{-1}I\)。** 这是 episodic，不是一辈子累计。Fig. 6 的三个对照也在：`random`（冻住随机编码器）、`nonepisodic`（终身不清）、`q_encoder`（用 Q 网络倒数第二层，不用 IDM）。

5. **bonus 除以运行标准差 \(\sigma_b\)。** 原文 Appendix 的尺度归一化。我们用 GPU 上的 Welford，不把标量同步回 CPU。

## 和原文不同的地方

原文是 on-policy IMPALA/PPO，环境是 Procgen / MiniHack / Habitat：奖励稀疏，每局地图还变。课程起点是 off-policy DDQN，马里奥默认奖励是很密的 \(\Delta x\)，\(\gamma=0.9\)，而且一条命掉了也要当终止。下面这些是为了接上这个设定，不是原文算法的一部分。

| 我们改了什么 | 原文 | 为什么要改 |
|---|---|---|
| 宿主算法换成 DDQN | IMPALA / PPO，bonus 当步就用掉 | Replay 里的 bonus 会过期。默认做法是采集时写成 \(r^{\mathrm{ext}}+\beta b\)。后来的 fresh-replay 把 \(r^{\mathrm{ext}}\) 和单位 bonus 分开存，取样时再乘当前的 \(\beta(t)\exp(-\mathrm{age}/\tau)\) |
| 掉一条命也重置 \(C^{-1}\) | 只在 episode 结束重置 | DDQN 把掉命当成 terminal。不重置的话，同一条命里的椭圆还带着上一条命的方向 |
| FP32 + 每 64 步对称化 \(C^{-1}\leftarrow\frac12(C^{-1}+C^{-\top})\) | 论文实现基本是 FP64 | GPU 上 FP64 大约只有 FP32 吞吐的 1/32。FP32 的 rank-1 更新会慢慢不对称。500 步最大误差：FP64 \(1.86\times10^{-16}\)，FP32、\(N=16\) 是 \(7.79\times10^{-5}\) |
| 试过 FP16 AMP，然后关掉 | 无 | IDM 那次前向 FP16 比 FP32+TF32 慢大约 38%（23.2 ms 对 16.8 ms）。训练保持 FP32 + TF32 + fused Adam |
| 编码器和 Q 网络分开，评估时 E3B 参数是 0 | 论文的 policy 和 encoder 都在训练图里 | `MarioQNet` 不动。IDM 大约 26 万参数，是 Q 网络的 18%。`save_policy` 只存 Q，所以 `verify.py` 不用改 |
| 输入是 \(4\times64\times84\) 灰度，32 通道 ELU CNN | 论文编码器跟各自环境走 | 核和步长对齐课程的 Q 网络（8/4、4/2、2/1），输出维 128。ELU + 线性投影是原文 Appendix C.2.1，让嵌入正负都有 |

再往后的三步是实验结果逼出来的，代码在同一个模块里，实验设计记在 An 的变体上。被问到“和原文公式差在哪”要能讲：

1. **L2 归一化 \(\phi\leftarrow\phi/\|\phi\|_2\)，\(\lambda\) 从 0.1 改到 0.01，bonus 裁到 5，重置时用出生帧 \(s_0\) 先更新一次 \(C^{-1}\)。**  
   原文只靠 \(\sigma_b\)。IDM 的交叉熵会把 \(\|\phi\|_2\) 推到大约 50，而 \(b\propto\|\phi\|^2\)，原始 bonus 到大约 4500，Q 和 TD loss 一起爆，1-2 关是 0/3。单位球上 \(\|\phi\|_2=1\)，bonus 回到大约 13，1-2 才重新打过。

2. **\(\beta\) 不再是常数。** 先 5 万步从 0 升到 0.4（这段 IDM 准确率还接近随机，大约 24%），再线性降到 0.05。常数 \(\beta=1.5\) 会拖慢第一次过 1-1，后期也干扰 1-2 的起跳。

3. **解耦的 \(Q_{\mathrm{int}}\) 是额外变体，不是 E3B 原文。** 外在奖励进原来的 Q，bonus 进另一个小 Q，行动时 \(\arg\max(Q_{\mathrm{ext}}+\beta Q_{\mathrm{int}})\)，评估只用 \(Q_{\mathrm{ext}}\)。

原文的三个前提在马里奥上都不成立，所以 raw Eq. 1 打不过 DDQN 是预期结果，不是实现错了：奖励不稀疏（\(\Delta x\) 每步就有）、不是每局换地图、也不是 on-policy。把 \(\Delta x\) 拿掉、改成每 1000 像素才给一次奖励之后，E3B 的探索优势才回到论文那个量级（距离大约 2.3 倍，回报大约 2.6 倍）。

## 速度

两套数不要混。

- **只步进环境**（这台机器，2026-12，没有学习）：1 个 `FastMarioEnv` 大约 235 steps/s；8 路或 16 路大约 1200–1400 steps/s，**大约 5–6 倍**。16 路并不比 8 路更快，Python 的帧堆叠和线程派发还在。
- **整段训练**（Ibex，采集加更新）：单环境大约 86 steps/s，16 环境的这条 GPU 管线是 **550–740 steps/s**。管线是：CPU 线程在跑 NES 的同时，GPU 做 2 次 DDQN 更新；replay 以 `uint8` 留在 GPU 上；16 个 \(C^{-1}\) 一次 `bmm`。

Sherman–Morrison 本身不是瓶颈。`python e3b.py` 里单独的更新大约是一万七千步每秒。慢的是模拟器和每步的 Python。

## 被追问时

- **bonus 为什么不加根号？** 加了就对不上 \(1/(N+\lambda)\)。原文 Equation 1 就没有根号。
- **为什么不每步求逆？** \(d=128\) 时求逆是 \(O(d^3)\)，rank-1 更新是 \(O(d^2)\)，而且 \(u\) 和 bonus 是同一次矩阵向量乘。
- **FP32 会不会把椭圆乘坏？** 会漂，所以每 64 步对称化。和精确求逆比，500 步最大元素误差在 \(10^{-4}\) 这一档，单位测试在 `e3b.py` 里。
- **评估为什么看不出 E3B？** bonus 只加在训练奖励上。存盘的是原来的 `MarioQNet`。
