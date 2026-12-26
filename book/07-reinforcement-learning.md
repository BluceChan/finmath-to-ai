# 07　强化学习基础：从回报到策略梯度

> 原稿线索：《强化学习的过去、现在与未来》《奖励模型》，以及《11.27 工作数学补充》中的 RL 部分。前者是访谈的二手整理，观点需署给讲者与时间；本章优先补上离散时间 MDP 的可检验主线。HJB 是连续时间控制的选修支线，不是 PPO 的前置。

## 7.1 一个决策问题由什么构成？

有限折扣 MDP 可写为 $(\mathcal S,\mathcal A,P,r,\gamma)$：状态 $s\in\mathcal S$，动作 $a\in\mathcal A$，转移核 $P(\cdot\mid s,a)$，转移后获得的奖励 $R_{t+1}$，折扣 $\gamma\in[0,1]$。随机策略 $\pi(a\mid s)$ 决定在状态上的动作分布。统一奖励下标很重要：

$$
R_{t+1}=r(S_t,A_t,S_{t+1}),\qquad
G_t=\sum_{k=0}^{\infty}\gamma^kR_{t+k+1}.
$$

$G_t$ 是回报， $R_{t+1}$ 是下一期奖励；两者不是同一对象。策略的价值函数与动作价值定义为

$$
V^\pi(s)=\mathbb E_\pi[G_t\mid S_t=s],\qquad
Q^\pi(s,a)=\mathbb E_\pi[G_t\mid S_t=s,A_t=a].
$$

固定策略的 Bellman 期望方程是

$$
V^\pi(s)=\sum_a\pi(a\mid s)\left[\bar r(s,a)+
\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')\right]
=\bar r_\pi(s)+\gamma(P_\pi V^\pi)(s).
$$

对固定策略，这是线性方程组（有限状态且 $\gamma<1$ 时有唯一解， $V^\pi=(I-\gamma P_\pi)^{-1}\bar r_\pi$），不是最优化。若 $\gamma=1$，谱半径条件不再自动成立，需使用适当的吸收、平均奖励或随机最短路径框架。有限的模型、有界奖励、折扣与合适采样共同支撑常见结论；只说“RL 学试错”会漏掉这些假设。

## 7.2 最优控制：Bellman 算子与不动点在说什么？

定义 Bellman 最优算子

$$
(BV)(s)=\max_a\left\lbrace{}r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')\right\rbrace.
$$

有限 MDP、有界奖励、 $0\le\gamma<1$ 时， $B$ 在 $\Vert\cdot\Vert_\infty$ 下是 $\gamma$ 压缩： $\Vert{}BV-BW\Vert_\infty\le\gamma\Vert{}V-W\Vert_\infty$。Banach 不动点定理给出唯一 $V^\ast$ 满足 $V^\ast=BV^\ast$，值迭代 $V_{k+1}=BV_k$ 收敛到它，且贪心策略可取到最优。注意 $V_{k+1}=BV_k$ 的 $k$ 是计算迭代次数（伪时间），不是日历时间，也不是“市场已经完成定价”。

从 $V_0=0$ 出发做 $h$ 次得到的 $B^h0$ 是最长 $h$ 期的有限期值函数，通常不等于已收敛的无限期 $V^\ast$。最小化成本时把 max 换 min；若用 $V$ 表示效用而非成本，符号约定不同。最优性方程与“强化学习终将找到最优策略”之间还隔着函数逼近、采样、探索与计算；压缩性证明针对给定 MDP 上的精确算子。

策略迭代是另一条路线：先评估当前策略的 $V^\pi$，再令 $\pi'$ 在每状态贪心于 $Q^\pi$，重复。在适当条件下单调改善并有限步到最优；它说明评估与改进是两种不同运算。

## 7.3 从精确算子到样本：TD 与 Q-learning

没有转移矩阵时，时序差分预测用

$$
\delta_t=R_{t+1}+\gamma V(S_{t+1})-V(S_t),\qquad
V(S_t)\leftarrow V(S_t)+\alpha_t\delta_t.
$$

对表格价值，合适的步长条件（如 $\sum_t\alpha_t=\infty$、 $\sum_t\alpha_t^2<\infty$）、充分访问、合适的有界性下，TD(0) 收敛到固定策略的 $V^\pi$。这里需处理的是 Markov 样本的相关性、自举误差与步长，而不是把独立同分布随机逼近定理直接套用。 $\gamma=1$ 只是让上述压缩证明失效，不表示所有相关收敛或控制定理失效。

Q-learning 用

$$
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+\alpha_t
\left[R_{t+1}+\gamma\max_{a'}Q(S_{t+1},a')-Q(S_t,A_t)\right].
$$

它学习的是最优动作价值，其目标不依赖当前行为策略；为收集数据仍需探索，如 $\varepsilon$-贪心。SARSA 则用实际下一动作的 $Q(S_{t+1},A_{t+1})$ 做目标，对应在策略路线。表格收敛定理不能不加论证地移植到神经网络函数逼近：参数更新同时改变多个状态的预测与目标，Bellman 压缩不再直接成为参数空间的压缩。在函数逼近、自举与离策略数据同时出现时，即使线性参数化也可能发散；目标网络、回放缓冲区、适当步长与稳定化是缓解，不是对全部环境的保证。

策略梯度也不是“对不动点隐式求导”。它是直接微分期望回报的估计量；只有特定可微不动点或隐式层才有相应隐函数定理。TD/Q-learning 通过随机逼近求 Bellman 方程解；两者共享价值与优化的语言，却不是同一算法。

## 7.4 直接优化策略：似然比与基线

设 $\pi_\theta(a\mid s)$ 可微且有正概率支持所需动作。有限期/折现且满足可交换积分等正则条件时，轨迹的 score 恒等式给出

$$
\nabla_\theta J(\theta)
=\nabla_\theta\mathbb E_{\tau\sim\pi_\theta}[G(\tau)]
=\mathbb E_\pi\negthinspace{}\left[
\sum_{t=0}^{T-1}G_t\thinspace{}\nabla_\theta\log\pi_\theta(A_t\mid S_t)
\right].
$$

$G_t$ 是从 $t$ 起的回报，作用于此前所有对数概率会引入偏差；动作只影响未来回报，不能把未来奖励拿来乘过去动作的 score。若在时刻 $t$ 使用状态可测基线 $b(S_t)$：

$$
\mathbb E[\thinspace{}b(S_t)\nabla_\theta\log\pi_\theta(A_t\mid S_t)\mid S_t\thinspace{}]
=b(S_t)\sum_a\nabla_\theta\pi_\theta(a\mid S_t)=0.
$$

所以在适当可积条件下减去只依赖状态的基线不改期望梯度，却能减小方差；常数基线是特例。若基线 $b(s,a)$ 依赖当前动作， $\sum_a\nabla\pi(a\mid s)b(s,a)$ 不必为零，通常引入偏差。但是这不是说“任何动作依赖的基线都不合法”：评价 $S_t$ 时 $A_t$ 是已采动作， $G_t-b(S_t,A_t)$ 中 $Q^\pi(S_t,A_t)$ 依赖动作，却恰是 score 乘以优势来表达梯度；与“把 $Q$ 当函数在动作维上做零期望”是不同问题。概念上应分清基线、critic、优势与回报。

常用优势 $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$。小 $n$ 步估计、Monte Carlo 回报与自举 critic 是偏差—方差的不同选择。Actor–critic 用可微近似 $V_\phi$ 训练 critic，用优势的估计更新 actor；两者的优化目标与噪声不同，critic 的近似误差会进入 actor 更新。神经网络可近似的只能是这些期望的统计估计，不能把 $Q$ 的一次预测当真实最优。

## 7.5 GAE：把多步优势连起来

设已有一个 critic $V_\phi$，令 $\delta_t=R_{t+1}+\gamma V_\phi(S_{t+1})-V_\phi(S_t)$。广义优势估计（GAE）的常用形式为

$$
\hat A_t^{\mathrm{GAE}(\gamma,\lambda)}
=(1-\lambda)\sum_{n=1}^{\infty}\lambda^{\thinspace{}n-1}
\left[\sum_{i=0}^{n-1}\gamma^iR_{t+i+1}
+\gamma^nV_\phi(S_{t+n})-V_\phi(S_t)\right],
$$

实际按轨迹终点截断；等价递推为

$$
\hat A_t=\delta_t+\gamma\lambda\thinspace{}\hat A_{t+1},
\qquad \hat A_T=0\ \text{（终止或按标记自举）}.
$$

$\lambda=0$ 给一步 TD 误差； $\lambda=1$ 给 Monte Carlo 回报减 critic。用未折现和版本时 $\gamma=1$，需固定约定，不能把两个版本混着写。若 critic 恰为真实 $V^\pi$，这些多步估计在适当条件下期望上都指向优势；此时强调“ $\lambda$ 越大偏差越大、方差越大”并不成立。实际 critic 有近似误差， $\lambda$ 是偏差—方差旋钮，且折现与优势尺度会影响梯度估计。原稿曾写“内层 V 项望远镜消掉”，但只有带折现权重的和才逐项消去自举值：从 $t$ 延续至终点后的 $T$ 步（动作时刻 $t,\ldots,T-1$）满足 $\sum_{j=t}^{T-1}\gamma^{j-t}\delta_j=\sum_{j=t}^{T-1}\gamma^{j-t}R_{j+1}+\gamma^{T-t}V(S_T)-V(S_t)$。因此不是只剩奖励。当 $\gamma=\lambda=1$、只在末端获得 $R_T$、 $V(S_T)=0$ 时，优势才化为 $R_T-V(S_t)$；折扣、终局自举与时间索引都必须固定。

GRPO 的组内相对优势将在后训练章出现，它不使用 learned critic，不意味着基线不再需要条件。这里的 GAE 也不要求先读 SDE；概率、条件期望与一维优化就足够开始。

## 7.6 一个可以手算的软策略例：KL 正则 bandit

取单状态、多臂 bandit，参考分布 $q$、奖励 $r$、温度 $\beta>0$。最大化

$$
\mathbb E_{a\sim\pi}[r(a)]-\beta\thinspace{}\mathrm{KL}(\pi\Vert q)
$$

得到指数倾斜 $\pi^\ast(a)\propto q(a)e^{r(a)/\beta}$；可用拉格朗日或直接配方验证。它不是策略梯度算法本身，而是特定正则单步目标的最优解。
[KL bandit 实验](../labs/03_kl_bandit.py) 对闭式与数值优化做一致性检查，不用于证明大模型 RL 收敛。把它说成“DPO 在同一不动点上”的证明也会跳步：DPO 还需要把最优策略关系带入偏好 BT 似然后得到替代损失（第 09 章）。动作概率、后验与 Gibbs 分布可以在受限设定同形；“同形”是起点，不是一般等同。

## 自检

1. 令 $S=\lbrace0,1\rbrace$、一个动作， $P$ 为置换矩阵、 $\gamma=1$。 $V=\bar r+PV$ 是否总有唯一解？写出奇异时的一个相容条件。
2. 证明状态基线不改变 policy gradient 的期望。若把 $b(S_t)$ 换成 $b(S_t,A_t)$，证明哪一步失效。
3. 写出从 $V_0=0$ 做 $h$ 次值迭代与无限期 $V^\ast$ 的两种解释。为什么 $h$ 不能当混合时间？
4. 对终止状态设 $V(S_{T+1})=0$，验证 GAE 的递推与 $\lambda=1$ 情形。原稿的望远镜错误错在哪一项？
5. 线性函数逼近下的自举离策略为什么可能发散？指出“压缩性”证明失效的具体位置。
6. 从 $Q=TQ$ 到用样本更新 $Q$，中间增加了哪三个保证？若已把 $\pi_\theta$ 写成 KL 正则最优，为什么不能立刻称已推导出 DPO？

> 数值与 Bellman 算子见 [02 章](02-stationarity-and-optimality.md)、[Bellman 实验](../labs/02_bellman_operators.py)。下一步 [08 章](08-policy-gradient-ppo.md) 讨论重要性采样、剪裁代理与 GRPO 的偏差。
