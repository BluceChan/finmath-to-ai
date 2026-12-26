# 08　PPO：重要性采样、概率比与截断代理

> 原稿线索：《PPO 解读》及后训练笔记中的 CLIP、优势与 KL。PPO 是信赖域策略优化思路的一种工程近似，不是 HJB 的解，也不是“策略梯度加一个 clip 就得到全局最优”。本章先沿 [07 章](07-reinforcement-learning.md) 的 $A_t,V_t,\hat A_t$，再讨论数据复用。

## 8.1 为什么需要离策略的代理

策略梯度 $\nabla_\theta J$ 的轨迹从 $\pi_\theta$ 采。数据一旦由旧策略 $\pi_{\mathrm{old}}$ 采得，更换参数后的期望不能无条件当成新策略的回报。重要性采样给出恒等式（新旧策略支持匹配、所需期望存在）：

$$
J(\theta)=\mathbb E_{\tau\sim\pi_{\mathrm{old}}}
\negthinspace{}\left[\frac{p_\theta(\tau)}{p_{\mathrm{old}}(\tau)}G(\tau)\right],
\qquad
\frac{p_\theta(\tau)}{p_{\mathrm{old}}(\tau)}
=\prod_{t=0}^{T-1}
\frac{\pi_\theta(A_t\mid S_t)}{\pi_{\mathrm{old}}(A_t\mid S_t)}.
$$

整条轨迹的密度比是乘积；对某一时间步，常只取单步比

$$
\rho_t(\theta)=\frac{\pi_\theta(A_t\mid S_t)}
{\pi_{\mathrm{old}}(A_t\mid S_t)}.
$$

用优势替代 $G_t$ 并取单步比，得到 $\mathbb E_{S,A\sim\pi_{\mathrm{old}}}[\rho_t(\theta)A_t]$ 型代理。它是局部重要性加权近似：状态访问分布本身也依赖策略，单步比不把整条轨迹修正回精确目标。对新旧策略相距不远的更新，一阶/二阶局部近似才是有用的出发点；对任意大更新称“完全无偏的目标 J(θ)”不成立。这里的 $\pi_{\mathrm{old}}$ 可以是上一个 epoch 的冻结快照，也可以是一批数据收集时的策略；实现中要说明其时间点。有限 rollout 的终止状态、折扣与 GAE 自举继续沿用第 07 章约定，不能因为改用比率就改成另一种折扣目标。

## 8.2 从 TRPO 到“悲观代理”

在平均 KL 信赖域内最大化局部代理：

$$
\max_\theta\ \mathbb E_{S,A\sim\pi_{\mathrm{old}}}
[\rho_t(\theta)A_t],\qquad
\mathbb E_{S\sim\pi_{\mathrm{old}}}
[\mathop{\mathrm{KL}}(\pi_{\mathrm{old}}(\cdot\mid S)
\Vert\pi_\theta(\cdot\mid S))]\le\delta.
$$

记策略梯度 $g$、策略分布的 Fisher/信息矩阵 $F$；对目标与 KL 约束做二阶近似、并在小步长下解线性化约束，得到方向

$$
\Delta\theta\approx
\sqrt{\frac{2\delta}{g^\top F_\theta^{-1}g}}\thinspace{}
F_\theta^{-1}g
$$

（ $\theta$ 处的 $g,F_\theta$ 按所需策略分布计算，偏差与近似保证只适用于相应模型与步长）。这是自然梯度方向的信赖域版本；只把 KL 加进无约束罚项时，驻点/第一步近似是 $(1/\beta)F^{-1}g$，与上式不同；固定罚系数也不能自动保证 KL 约束，常要调 β 或共轭梯度、线搜索和回溯。TRPO 的求解昂贵，PPO 的动机之一是得到更便宜、经验上可用的改进。

PPO-Clip 在采样批次上最大化

$$
L^{\mathrm{CLIP}}(\theta)=\mathbb E_t\left[
\min\bigl(\rho_t(\theta)A_t,\thinspace{}
\mathop{\mathrm{clip}}(\rho_t(\theta),1-\varepsilon,1+\varepsilon)A_t\bigr)
\right],
\qquad \varepsilon>0.
$$

在外层 $\mathbb E_t$ 中， $(S_t,A_t)$ 来自旧策略； $A_t$ 可以是 GAE 估计并常做优势标准化，标准化只是数值尺度处理，不改变它是估计量的事实。 $\mathop{\mathrm{clip}}(x,l,u)=\max(l,\min(u,x))$，更新做 ascent 时就最大化该式（等价于对负式做 descent）。这替代式不是原始 RLHF 回报，不是价值函数，也不是 KL 散度；不把一个批次 min 的期望、实现中的多个损失与熵项混成一个符号。

## 8.3 截断具体做了什么？

令 $A_t=1$。 $\rho_t$ 在 $[1-\varepsilon,1+\varepsilon]$ 内时 proxies 相等； $\rho_t>1+\varepsilon$ 时被截断值是常数 $(1+\varepsilon)A_t$，且小于 $\rho_tA_t$，min 取常数； $\rho_t<1-\varepsilon$ 时 min 取 $\rho_tA_t$，并未取常数。于是“沿该优势的改进方向走得太远”的部分损失梯度为零；但若离旧策略概率已小于下界，损失仍有梯度。令 $A_t=-1$，符号反转： $\rho_t<1-\varepsilon$ 时截断分支胜出，梯度为零； $\rho_t$ 很大时仍取 $\rho_tA_t$，可把它拉回。按小步从 $\rho_t=1$ 改变：正优势增大 $\rho_t$、负优势减小 $\rho_t$，动作概率在相对优势所鼓励的方向被推进；越过相应边界的“过度改进”不再从这个样本获得推力。因此常见的说法“clip 只截掉过度改进的一侧梯度，鼓励反向的运动仍有修正”有内容，但必须提优势符号、比率区间与分支；说“只要超出范围梯度就全为零”不对。

在 $\rho_t=1$ 且 $\theta=\theta_{\mathrm{old}}$ 处， $\partial\min(\rho A) /\partial\rho=A$，截断未生效；优势为零时梯度才为零。首次对同批数据做更新并不因“首步 clip”而被禁止，除参数初值、熵/正则、数值或额外项之外，首步也不是因 clip 变得无梯度。在线采样不等于样本只训练一次；常见实现会在同一 rollouts 上分 minibatch 做若干 epoch。每个 epoch 开始时若把旧策略快照固定，则首个 minibatch 可能仍有 $\theta=\theta_{\mathrm{old}}$，之后参数已变；若设 $\theta_{\mathrm{old}}$ 为当前 batch 采集时刻，也同样要追踪快照。critic 也更新会改变自举目标，不能只盯 ratio。clip 仅改变代理中该样本的损失贡献，并不把参数投影到某个 KL 球，不保证全局训练中每一步的 KL 都受 $\varepsilon$ 限制；连续、熵、价值损失等也可能使策略变远。

PPO 原型的另一形式给 KL 惩罚：目标中减去 $\beta\mathop{\mathrm{KL}}(\pi_{\mathrm{old}}\Vert\pi_\theta)$，并可按测得的 KL 调 $\beta$。惩罚参数化、平均 KL 的定义与 clip 的逐样本概率比不是同一数学对象。PPO-Clip 在有限样本、近似 critic、非凸神经网络参数化下并没有“每次更新保证真实回报单调”的通用定理；它是带悲观分支的代理，不是精确信赖域求解器，也不是对真实目标下界。TRPO 的 KL 约束是期望意义，不是每个状态点同时约束；两者都不能仅凭名称宣称安全或稳定。把裁剪常数和 KL 罚系数的数值、基准数据集上的结论直接搬到金融策略、在线交易或不同动作空间，也缺验证。

## 8.4 一个可手算的自检

设只有一个状态，两个动作，旧策略 $\pi_{\mathrm{old}}(a_1)=\pi_{\mathrm{old}}(a_2)=0.5$， $\varepsilon=0.2$。取优势估计 $A_1=1,A_2=-1$，忽略所有其他损失。由 $L^{\mathrm{CLIP}}$ 的定义，逐动作代入得

$$
J_{\mathrm{clip}}(\theta)
=\frac12\min\negthinspace{}\bigl(\rho_1,\mathop{\mathrm{clip}}(\rho_1,0.8,1.2)\bigr)
+\frac12\min\negthinspace{}\bigl(-\rho_2,-\mathop{\mathrm{clip}}(\rho_2,0.8,1.2)\bigr).
$$

注意第二项有两个负号：直接写成 $-\frac12\min(\rho_2,1.2)$ 会选错截断分支。也可用 $\min(-a,-b)=-\max(a,b)$ 化简第二项。这里 $\rho_1=2\pi_\theta(a_1)$、 $\rho_2=2\pi_\theta(a_2)=2-\rho_1$，新策略概率和为 1。令 $p=\pi_\theta(a_1)\in[0,1]$，逐区间检查得到

$$
J_{\mathrm{clip}}(p)=
\begin{cases}
2p-1, & 0\le p\le0.6,\cr
\dfrac15, & 0.6\le p\le1.
\end{cases}
$$

更明确地说，在 $[0,0.6]$ 上皆 $J_{\mathrm{clip}}=2p-1$； $p\ge0.6$ 后 $J_{\mathrm{clip}}=0.2$ 是常数。计算核对： $p=0.5$ 得 $0$， $p=0.6$ 得 $0.2$， $p=0.7$ 仍为 $0.2$；在 $(0.6,1]$ 上导数为零。原因是 $p>0.6$ 同时令鼓励动作的 $\rho_1>1.2$，被正优势侧截断，而另一动作 $\rho_2<0.8$，负优势的 min 取到常数分支；两个动作的比率由同一单纯形联动。若 $p\in(0.4,0.6)$，两比率都在区间内，两项都保留梯度；若 $p<0.4$，动作 2 的比率超过 1.2，但负优势下 $\min(-\rho_2,-1.2)=-\rho_2$，并没有被截断。也就是说，边界是否生效取决于比率越界方向与优势符号，而不是只看 $\rho\notin[0.8,1.2]$。

于是正优势鼓励 a1 的概率增加：在 $p<0.6$ 时目标随 p 上升，越过后该项完全平；这符合“只对沿优势方向的过度改进悲观”。但不能把整个目标在 p>0.6 的常数性叫作“策略参数被投影到 KL 球”或“所有样本梯度为零”：这里是极简二动作模型的代数结果，其他项、其他动作与多状态样本仍可能不同。这个例子也提醒实现者核对 $A$ 的符号与 clip 的先后；若把负项写成 $-\frac12\min(\rho_2,1.2)$，就会错误地让 $p>0.6$ 时仍有负值继续推动更新。概率单纯形使比率不独立，多动作手算必须把其他概率也同步变化。

## 8.5 token 序列：PPO 用在语言模型上改变什么？

生成一个回答是一个 Markov 决策过程：状态为 prompt 加上已生成前缀，动作为下一 token，策略在词表上给条件分布。普通 RLHF 管线常用：

1. SFT 模型初始化并冻结参考策略 $\pi_{\mathrm{ref}}$；
2. 奖励模型给整段回答一个标量或少量判别信号；规则验证器可以给二元或以规则定义的分级反馈，它不等于学到的偏好奖励模型；
3. 采样回答，将终局奖励和逐 token 的 KL 塑形组合成优化信号；
4. 对策略做 PPO/GRPO 等更新，并监控 KL、长度、奖励失真与验证器投机。

目标常用形式为

$$
\max_\theta\ \mathbb E_{x\sim D,\ y\sim\pi_\theta(\cdot\mid x)}
\left[r(x,y)-\beta\sum_{t=1}^{|y|}
\log\frac{\pi_\theta(y_t\mid x,y_{\lt t})}
{\pi_{\mathrm{ref}}(y_t\mid x,y_{\lt t})}\right].
$$

KL 沿 token 求和来自条件 KL 链式分解，不是“每个 token 都给它加一个偏好模型分数”； $r$ 是终局结果时只计一次，若把同一 KL 又预先放进每次奖励再在目标里减一次则双计。优化器若从数据分布 $\pi_{\mathrm{old}}$ 取样本并复用，外层采样分布必须与优化时的 $\pi_\theta$ 区分；理论上的 RLHF 目标对 $x\sim D$ 取期望。KL 惩罚既可直接写入可微目标，也可在 rollout 时作为逐步信号交给策略梯度；后一种做法在计算奖励时固定所采样本的 log-prob 数值，梯度来自 score 项。两种梯度账不能混成同一个停止梯度公式，更不能把显示目标中的 $\pi_\theta$ 一律截断而仍声称在优化它。熵奖励可维持随机性，不是无条件防熵坍缩保证；value/critic loss、clip fraction、KL、长度与 reward hacking 指标应一起看，不能把“奖励高”当成有用性或推理能力。

一个终局奖励经 GAE 展开到许多 token 上时，早期 token 的折扣贡献可能被稀释。若实际设置折现 $\gamma=1$、 $\lambda=1$、仅终局奖励且终局价值为零，各时刻共享的是同一个终局回报这一原始信号，优势仍会减去各自状态的基线。这仍发生在自回归状态链中，不等于严格多臂 bandit。只有在把整条回答压成一个动作、完全不分 token 状态时，才近似 bandit。这里的优势估计器是 [07 章](07-reinforcement-learning.md) 的 GAE，不是“不依赖基线的回报”；GRPO 拿掉 learned critic，也仍需谨慎处理组内均值/std 与长度归一，详见 [09 章](09-posttraining.md)。

## 自检

1. 从旧策略轨迹分布写重要性比。为什么 PPO 的 $\rho_t$ 只取单步比？如果外推到与旧策略相距很远，还应期待精确目标等价吗？
2. 分别取 $A>0,A<0$，列出 $\rho$ 小于、等于、大于 1 的情形，说明 min 选了哪个分支、梯度何时为零。 $\rho=1$ 时是否“clip 失效所以没梯度”？
3. 写出 TRPO 一步二次近似方向；固定 β 的罚项为何不等于原来的约束问题？PPO-Clip 与 TRPO 的保证范围差在哪？
4. 同一批 rollout 复用多个 epoch 可行吗？如何定义 $\pi_{\mathrm{old}}$？为什么“在线”不保证永不复用数据？
5. 写出 RLHF 的 KL 链式分解。终局 reward 与逐 token KL 同时相加时怎样避免双计？这里和 DPO 的替代损失差了什么？
6. 对 8.4 节手算，取 $\pi_\theta(a_1)=0.7,0.5,0.65$，判断各项分支和梯度。如果令 $A_2=0$ 而不是 $-1$，结果如何？

> PPO 是“带悲观分支的近似信赖域代理”；对 TRPO 的 KL 约束、KL 罚与 Clip 的区分，是后训练章讨论 GRPO/DAPO 变体的共同前提。
