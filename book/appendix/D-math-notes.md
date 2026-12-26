# 附录 D　数学先修卡：随机游走、协方差与二次变差

> 这组短注对应原稿里不成整章的数学补充。它们不是可以跳过的装饰：后文对“平稳”“路径积分”“生成元”的误读，多数来自把有限样本的统计量、样本路径的性质与概率分布的性质混为一谈。

## D.1 随机游走：方差增长不等于分布漂移

设 $X_1,X_2,\ldots$ 独立同分布， $\mathbb E X_i=0$、 $\mathop{\mathrm{Var}}X_i=\sigma^2\in(0,\infty)$，令 $S_n=\sum_{i=1}^nX_i$， $S_0=0$。则

$$
\mathbb E S_n=0,\qquad \mathop{\mathrm{Var}}S_n=n\sigma^2,\qquad
\mathop{\mathrm{Cov}}(S_s,S_t)=\sigma^2\min(s,t).
$$

零均值时 $\mathop{\mathrm{Cov}}(S_s,S_t)=\mathbb E S_sS_t$；这里用的是独立增量与同方差，不是把“协方差为零”误当作全独立。 $S_n$ 的均值恒定，但方差随时间增长，二阶矩结构不是平移不变的，故原序列不是弱平稳；可研究增量序列或把时间倒序成反向鞅，不能因某个变换平稳就说原路径平稳。

若方差有限且 i.i.d.，Donsker 型不变原理给出 $\lfloor nt\rfloor$ 上的缩放过程 $S_{\lfloor nt\rfloor}/(\sigma\sqrt n)$ 在路径空间弱收敛到标准布朗运动。它要求标度正确、增量条件；没有普适的“随机游走必收敛”结论。稳定重尾增量的自相似极限可能不是布朗运动，相关性也可能改变缩放与极限。

## D.2 协方差：对象、符号与边界

对平方可积随机变量，协方差是中心化变量在 $L^2$ 中的内积：

$$
\mathop{\mathrm{Cov}}(X,Y)=\mathbb E[(X-\mathbb EX)(Y-\mathbb EY)]
=\mathbb E[XY]-\mathbb EX\thinspace{}\mathbb EY.
$$

双线性由此展开； $\mathop{\mathrm{Var}}(X\pm Y)=\mathop{\mathrm{Var}}X+\mathop{\mathrm{Var}}Y\pm2\mathop{\mathrm{Cov}}(X,Y)$。 $\mathop{\mathrm{Cov}}(X,X)=\mathop{\mathrm{Var}}X\ge0$。 $\mathop{\mathrm{Cov}}(X,Y)=0$ 只是不线性相关，不推出独立；联合高斯且二阶矩有限时，零相关与独立才等价，不能把它推广到任意两变量。

当 $\mathop{\mathrm{Var}}X>0,\mathop{\mathrm{Var}}Y>0$ 时， $\rho_{XY}=-1$ 当且仅当几乎处处

$$
\frac{X-\mathbb EX}{\sqrt{\mathop{\mathrm{Var}}X}}
=-\frac{Y-\mathbb EY}{\sqrt{\mathop{\mathrm{Var}}Y}},
$$

即完全负仿射关系。证明是 Cauchy–Schwarz 等号条件；反向由线性组合方差为零推出。不等式的等号还要求有限二阶矩与正方差； $\rho=-1$ 不是“两个分布各自取负”，也不表示独立。 $\rho=0$ 不推出独立；取有有限三阶绝对矩的中心对称随机变量 $X$（如标准正态或 Rademacher），令 $Y=X^2$，则 $\mathop{\mathrm{Cov}}(X,Y)=\mathbb E X^3=0$，但二者显然不独立。样本协方差常用分母 $n-1$ 以对 i.i.d. 方差作无偏估计，这不是“协方差必须减去一个自由度”的定义；样本相关性也不自动刻画因果。

## D.3 差商、二次变差与随机增量

对紧区间 $[a,b]$ 上一条连续可微的路径 $f$，右差商 $(f(t+\Delta)-f(t))/\Delta$ 近似导数，误差为高阶截断项；二次差分的和

$$
\sum_{i=0}^{n-1}[f(t_{i+1})-f(t_i)]^2
\le \max_i|\Delta f_i|\sum_i|\Delta f_i|
\le \Delta\sup|f'|\thinspace{}(b-a)\sup|f'|=O(\Delta)\to0
$$

（网格最大步长 $\Delta=\max_i\Delta t_i\to0$）。一次变差 $\sum|\Delta f_i|$ 有有限的全变差上界；它与二次变差不是同一量。对布朗运动， $B_{t_i}-B_{t_{i-1}}$ 独立、均值零、方差 $\Delta t_i$，于是

$$
\mathbb E\sum_i(\Delta B_i)^2=\sum_i\Delta t_i=T-t,
$$

$$
\mathop{\mathrm{Var}}\sum_i(\Delta B_i)^2
=2\sum_i(\Delta t_i)^2\le2\max_i\Delta t_i\sum_i\Delta t_i\to0.
$$

因此沿细网格，平方和均方收敛到 $T-t$；连续修正后可得几乎处处二次变差 $\lbrack B\rbrack_T=T$。与此同时 $\sum_i|\Delta B_i|$ 的期望约为 $\sqrt{2/\pi}\sum_i\sqrt{\Delta t_i}$，随网格加密发散，说明粗糙路径不是通常意义下的有界变差。随机变量的方差 $\mathop{\mathrm{Var}}(B_T)=T$ 与路径的二次变差 $\lbrack B\rbrack_T=T$ 数值同形，但对象不同；“ $dB^2=dt$”是 Itô 运算的缩记，不是普通微积分里独立的公理，也不能用它替代对随机积分定义与可积性的核对。一般连续平方可积鞅 $M$ 的二次变差 $[M]$ 是另一路径过程；对一般半鞅存在类似分解，但不等于确定性 t。原稿中“任意过程都有路径二次变差”的说法需这些前提。

## D.4 从生成元到 Fokker–Planck 与 Feynman–Kac

对标量/向量 Itô 扩散

$$
dX_t=b(X_t,t)\thinspace{}dt+\sigma(X_t,t)\thinspace{}dW_t,
$$

其无穷小生成元在合适的光滑、增长与可积条件下是

$$
\mathcal L_t f(x)
=b(x,t)\cdot\nabla f(x)
+\frac12\mathop{\mathrm{tr}}\negthinspace{}\bigl[\sigma(x,t)\sigma(x,t)^\top D^2f(x)\bigr].
$$

这是作用于可检验函数 f 的算子，不是“随机过程的概率密度”。如果 $X_0\sim p_0$，其边际密度 $p(t,x)$ 在前向 Kolmogorov/Fokker–Planck 方程中演化；两者由对偶关系联系，但不是同一个对象。零漂移、常方差时生成元 $\tfrac12\sigma^2\Delta$；纯布朗运动的路径测度是 Wiener 测度，但一般漂移/方差扩散的路径律不是，把二者都叫 Wiener 测度会抹掉 drift 与等价测度条件。

对扩散，定义 $u(t,x)=\mathbb E_{t,x}[g(X_T)]$，在足够正则时满足 backward equation $\partial_tu+\mathcal L_tu=0$、终值 $u(T,x)=g(x)$。加入贴现率 r 时，值函数满足 $\partial_tu+\mathcal L_tu-r u=0$。这是偏微分方程与期望的一类联系，不是全部 PDE 都是 Bellman 方程，也不是所有 Feynman–Kac 表示都满足无套利/风险中性解释。带控制时生成元含控制，最优值满足的是非线性 HJB 方程；见 [03 章](../03-control-hjb.md)。PDE 的 well-posedness、边界条件、粘性解/经典解差异与验证定理，不能由写出形式方程自动得到。

## D.5 时齐性、卷积与离散化

时齐 Markov 核 $P_t(x,B)$ 满足 $P_{t+s}(x,B)=\int P_s(x,dy)P_t(y,B)$；转移半群 $(P_tf)(x)=\mathbb E_x[f(X_t)]$ 满足 $P_{t+s}=P_sP_t$， $P_0=I$。离散时间时 $P_t$ 换成 $P^n$（或适当插值）。生成元是 $t=0$ 的导数 $\mathcal Lf=\lim_{t\downarrow0}(P_tf-f)/t$。非时齐时，本附录按下标先起点后终点定义核 $(P_{s,t}f)(x)=\mathbb E_{s,x}[f(X_t)]$，它一般只满足双参数 Chapman–Kolmogorov 关系 $P_{s,t}=P_{s,u}P_{u,t}$；不能无条件写成 $e^{(t-s)\mathcal L}$ 或单参数半群。第 03 章的流记作 $S_{t,s}$、下标先终点后起点，是同一对象的另一种排版约定。系数显含 t 也不总等于过程行为非时齐，反过来，形式时齐也可能只在受限域成立；需指定状态空间、初始测度与核的条件。

对常规平移卷积离散化，卷积 $(p\ast{}k)(x)=\int p(x-y)k(y)dy$ 适合独立增量之和的密度（条件满足）。不是任意“看起来像积分”的核都自动是卷积，时变/非平移核未必。热方程的基本解与高斯卷积是典型例子。显式欧拉对一维热方程取 $r=\alpha\Delta t/(\Delta x)^2$ 时，标准稳定性条件 $r\le1/2$；隐式、Crank–Nicolson 或不同维数/系数会改变条件。Euler–Maruyama 对一般 Lipschitz 系数 Itô SDE 的强收敛阶在适当条件下为 $1/2$（加性噪声/特殊结构可提高），不是“永远有效”或所有问题都同阶。有限差分算局部变化率，不能替代对路径二次变差/随机积分的处理。

## D.6 可测性、可料性与策略

在带滤流 $\mathcal F_t$ 的概率空间上，策略 $H_t$（或 $\alpha_t$）应在做决定时可测且可料/适应（按离散/连续模型及积分定义选择合适版本），使得积分/条件期望存在。用 $t$ 之后才知道的信息选 $t$ 时动作，回测或“推导”就引入了前视偏差；记号和随机积分的先后不能修补这一点。路径上逐点不可行/不唯一确定的操作，应回到随机变量分布或可积的版本上讨论；但“路径不可算”不能直接推出“所有统计量都可算”，期望、鞅性与可料积分还需可积/正则条件。控制改变漂移或观测时，策略诱导的测度与见证信息必须分别说明；不要把这些条件统称为“模型知道就可行”。

## 自检

1. 写 $S_n$ 与 $S_m$ 的协方差并用协方差展开核验。 $S_n$ 均值恒定为何仍不弱平稳？Donsker 定理的缩放失效时可能缺哪个条件？
2. 用 Cauchy–Schwarz 证明 $\rho=-1$ 等价完全负仿射。给出一个相关为零但不独立的有限方差例子。
3. 用 $\mathbb E(\sum(\Delta B_i)^2-T)=0$、方差趋于 0，说明平方和为何收敛；为何 $\sum|\Delta B|$ 发散？这两个事实分别对应随机积分的哪一步？
4. 写出扩散生成元与 Feynman–Kac 终值问题。向前密度方程和向后 HJB 在未知量、终值/初值、线性性上分别差什么？
5. 若转移核显含 $t$，为什么不能直接套用 $P_t=P_1^t$ 型半群？请说明“时齐”的至少两个不同对象。
6. 显式热方程差分的 $r\le1/2$ 是稳定性还是收敛阶？欧拉–丸山的一般强收敛阶是多少，需哪些条件？

> 数值实验不替代上述条件检查；数学上的反例与边界本身就是本书正文的一部分。
