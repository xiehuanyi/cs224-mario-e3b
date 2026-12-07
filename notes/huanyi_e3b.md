# E3B：算法流程、马里奥上的改动、向量化加速

Henaff 等人，NeurIPS 2022。代码在 `e3b.py`（IDM、椭圆 bonus、Sherman–Morrison）和 `vec_experiment.py`（16 环境的训练循环）。评估不加 bonus，存盘只留原来的 `MarioQNet`，`verify.py` 不用改。

## 1. 原文算法怎么走

E3B 把「这一局里见过几次」从离散计数推广到像素。每一局里维护一个椭圆 $C_t$。新方向上的 bonus 大，反复走到的方向上 bonus 很快掉下去。

一局开始时

$$
C_0 = \lambda I, \qquad C_0^{-1} = \lambda^{-1} I, \quad \lambda > 0.
$$

$\lambda$ 是 ridge，保证 $C$ 可逆。之后每一步是下面这七件事。最后一件才把 $\bar r$ 交回给 $Q$。

**1. 走一步。** 策略在 $s_t$ 选 $a_t$，环境给出 $s_{t+1}$ 和外在奖励 $r^{\mathrm{ext}}$。原文的策略是 on-policy 的 IMPALA / PPO，这一步的奖励当步就用来更新，不进 replay。

**2. 用独立的逆动力学模型学特征。** 编码器 $\phi_\psi(s)\in\mathbb{R}^{d}$ 不和策略网络共享。一个小 MLP 只根据两帧的特征预测刚刚执行的动作：

$$
\mathcal{L}_{\mathrm{IDM}} = -\log P_\omega\big(a_t \mid \phi(s_t),\, \phi(s_{t+1})\big).
$$

损失里只有动作。计时器、云、金币闪光预测不了 $a_t$，会被丢掉；马里奥的位置、管子、坑能预测动作，会留下来。

**3. 用当前椭圆算 bonus，不开方。** 这是原文 Equation 1：

$$
b(s_{t+1}) = \phi(s_{t+1})^{\top} C_t^{-1} \phi(s_{t+1}).
$$

$\phi$ 如果是 one-hot，$C_t$ 是对角阵，上式精确等于 $1/(N_e(s)+\lambda)$，$N_e$ 是本局里的访问次数。不是 $1/\sqrt{N}$。

**4. 用 Sherman–Morrison 更新逆矩阵。** 每步对 $d\times d$ 矩阵求逆是 $O(d^3)$。$C$ 只加了一项 $\phi\phi^{\top}$，所以逆可以 $O(d^2)$ 就地改。令 $u = C_t^{-1}\phi$，上面的 $b$ 就是 $\phi^{\top} u$，更新为

$$
C_{t+1}^{-1} = C_t^{-1} - \frac{u u^{\top}}{1+b}.
$$

**5. 合成这一步真正用于学习的奖励。** 原文用 bonus 的运行标准差 $\sigma_b$ 把尺度稳住，$\beta$ 是常数：

$$
\bar r_t = r^{\mathrm{ext}}_t + \beta \,\frac{b_t}{\sigma_b}.
$$

到这里 bonus 的计算结束。$\bar r_t$ 才是后面策略看到的 $r$。

**6. $\bar r_t$ 拿去更新策略，下一步用更新后的策略选动作。** 原文是 on-policy：$\bar r_t$ 当步进入 return，更新当前的 IMPALA / PPO。新画面的 $\bar r$ 高，离开旧画面的动作概率就上升。

我们的策略是 Double DQN。$\bar r_t$ 和 $(s_t, a_t, s_{t+1}, d_t)$ 一起进 replay。抽出来训练时分两步，和 `ddqn.py` 里的 `ddqn_target_from_q_values` 一样。

下一步该选哪个动作，用正在学的网络决定，避免目标网络自己又选又打分：

$$
a^{*} = \arg\max_a Q_{\mathrm{online}}(s_{t+1}, a).
$$

$Q_{\mathrm{online}}(s_t, a_t)$ 要拟合的数是

$$
\bar r_t + (1-d_t)\,\gamma\, Q_{\mathrm{target}}(s_{t+1}, a^{*}).
$$

$d_t=1$ 表示这一步掉命或本局结束，后面那一项是 0。损失是 Smooth L1，只更新 `MarioQNet`。IDM 的交叉熵是另一条损失，只更新 $\phi$ 和动作头，不更新 $Q$。下一步的 $\epsilon$-greedy 读的就是这个 $Q$：bonus 高的转移把对应动作的 $Q$ 抬高，智能体更愿意再选它。

评估把 $\beta$ 拿掉，动作是 $\arg\max Q$。$\bar r$ 里的 bonus 不会出现在测试里，它只在训练时改过 $Q$。存盘也只存这个 $Q$。

**7. 本局结束，椭圆清掉。** $C^{-1}$ 回到 $\lambda^{-1}I$。下一局即使画面很像，也重新计「这局里见过没有」。这是 episodic，不是从训练开始一直累加。$Q$ 不清，清的只有 $C$。

原文能工作，靠三个前提：奖励稀疏或者很晚才到；每局环境会变（procedural level、3D 场景）；on-policy，$\bar r$ 当步就用掉，不会在 replay 里变成旧的 $r$。

## 2. 接到马里奥时，流程里改了哪几步

课程的起点是 off-policy Double DQN。奖励是很密的 $\Delta x$（向右大约每步 $+6$ 到 $+7$），$\gamma=0.9$，掉一条命就算终止。Equation 1 没有改。改的是 bonus 写进谁、椭圆何时清、$\phi$ 和 $\beta$ 的尺度。

**加进那个目标的 $\bar r$ 不再在采集时冻住。** 每次更新都从 replay 里取奖励。如果采集时就把 $\beta_{\mathrm{old}}\,b$ 加死，后来 IDM 和 $\beta$ 变了，目标里还是旧 bonus。buffer 里分开存 $r^{\mathrm{ext}}$ 和单位 bonus $\tilde b = b/\sigma_b$，取样时再合成

$$
\bar r = r^{\mathrm{ext}} + \beta(t)\,\tilde b.
$$

recency 版本再乘 $\exp(-\mathrm{age}/\tau)$，$\tau=8000$。评估时 $\beta=0$，目标里就只剩外在奖励。这只发生在测试；$Q$ 已经在训练里被带 bonus 的目标推过了。

**掉一条命也清椭圆。** DDQN 把掉命当成 terminal。只在整局结束才清的话，新的一条命还带着上一条命走过的方向。`done` 或掉命都把对应环境的 $C^{-1}$ 设回 $\lambda^{-1}I$。

**$\phi$ 的范数必须按住。** 原文只靠 $\sigma_b$。IDM 的交叉熵会把 $\|\phi\|_2$ 推到大约 50。$b$ 正比于范数的平方，原始 bonus 到大约 4500，Q 和 TD loss 一起胀，Stage 1-2 是 0/3。所以：

- $\phi \leftarrow \phi/\|\phi\|_2$，范数锁在 1；
- $\lambda$ 从 0.1 改到 0.01，否则单位球上的 ridge 会把 bonus 压得太小；
- 归一化后的 bonus 裁到 5；
- 重置时用出生帧 $s_0$ 先做一次 rank-1，开局站着不算全新方向。

做完之后 $\|\phi\|_2=1$，raw bonus 大约 13，1-2 从 0/3 回到 2/3。

**$\beta$ 改成先升后降。** 前 5 万步 IDM 准确率还接近随机（大约 24%），这段 $\beta$ 从 0 线性升到 0.4，避免用噪声 bonus 推策略。之后再线性降到 0.05，避免后期 bonus 干扰 1-2 的起跳。常数 $\beta=1.5$ 会把第一次过 1-1 拖到大约 350k 步。加上这个日程之后，3 个种子都过了 1-2，峰值分数 $39450\pm2215$。

Raw Equation 1 打不过 DDQN 是这三个前提都不成立，不是 Sherman–Morrison 写错了。把 $\Delta x$ 拿掉、改成每 1000 像素才给一次奖励之后，同样的 bonus 把距离拉开大约 2.3 倍、回报大约 2.6 倍，和论文的稀疏奖励设定一致。

## 3. 向量化：改了什么，快了多少

单环境训练是走一步 NES，再等 GPU 学完，再走下一步。模拟器在 CPU，网络在 GPU，两边互相等。

16 个环境的一个 tick 是：

1. GPU 对 16 个状态做一次 $\epsilon$-greedy，得到 16 个动作。
2. 16 个线程同时调用 `FastMarioEnv`。NES 的 `smb_step` 在 C++ 里放掉 GIL，所以这 16 步是真的并行。
3. 环境还在跑的时候，GPU 做 2 次 DDQN 更新（batch 256）。每次更新用的就是 replay 里的 $\bar r$，损失回到 $Q_{\mathrm{online}}$。IDM 每 2 次 Q 更新做一次，只动 $\phi$。这一步结束时，下一步用来选动作的 $Q$ 已经是新的。
4. 收回 16 帧。帧以 `uint8` 留在 GPU 上的 replay 里，采样不再把观测从 CPU 拷回来。
5. 16 个 $\phi$ 一次编码，16 个 $C^{-1}$ 一次 `bmm` 做 Sherman–Morrison。每 64 步做 $C^{-1}\leftarrow\frac12(C^{-1}+C^{-\top})$，把 FP32 rank-1 更新累积的不对称消掉。
6. `done` 或掉命的那几路，只清它们自己的 $C^{-1}$。

精度上不用 FP64。这类 GPU 上 FP64 大约只有 FP32 吞吐的 1/32。FP16 的自动混合精度量过，IDM 那次前向是 23.2 ms，FP32 加 TF32 是 16.8 ms，慢了 38%，所以训练保持 FP32、TF32 和 fused Adam。和精确求逆比，500 步的最大元素误差：FP64 是 $1.86\times 10^{-16}$，FP32、$N=16$ 是 $7.79\times 10^{-5}$。

速度要分成两套，不要混在一个倍数里。

| | 单环境 | 并行之后 | 倍数 |
|---|---:|---:|---:|
| 只步进，不学习（本机，2026-12） | 235 steps/s | 8 路或 16 路，1200–1400 steps/s | 约 5–6× |
| 整段训练，采集加更新（Ibex） | 约 86 steps/s | 550–740 steps/s | 约 6–9× |

16 路并不比 8 路更快。每步还有 Python 的帧堆叠和线程派发，环境数加上去之后这部分不消失，所以加速不是按 $N$ 线性的。

Sherman–Morrison 单独跑大约 17600 steps/s，不是瓶颈。慢的是模拟器。整段训练比「只步进」低一截，是因为 GPU 更新仍然占时间；提升来自两件事叠在一起：16 个 NES 同时走，以及它们在走的时候 GPU 已经在学习。
