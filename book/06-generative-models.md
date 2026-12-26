# 06　生成模型：密度、隐变量与去噪

> 原稿线索：《深度生成模型》，2023 年 CS236 公开课的中文笔记。这里不是十八讲逐讲转录，而是把“如何表示分布、如何训练、如何采样”连接为一条可查的路线。自回归、VAE、流、GAN、能量模型和扩散是对难点的不同取舍，不是同一模型的同义改名。

## 6.1 三个问题先分开

给数据分布 $p_{\mathrm{data}}$，参数模型 $p_\theta$，通常考虑

$$
\min_\theta D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert p_\theta)
=\min_\theta\left\lbrace-H(p_{\mathrm{data}})
-\mathbb E_{X\sim p_{\mathrm{data}}}[\log p_\theta(X)]\right\rbrace.
$$

在共同支撑等常规条件下，最小化前向 KL 与最大化样本平均对数似然方向一致。熵不含 $\theta$；KL 的数值不等于损失常数的数值。训练时有三个不同问题：能否**定义并归一化** $p_\theta$？能否**计算或下界**它的似然？能否**有效采样**并得到好样本？某模型在一个问题上占优，不表示自动在另两个问题上占优。评价样本质量还涉及分布距离、表示选择和任务，不能把负对数似然等同于“理解”。

## 6.2 因子分解：自回归模型

离散或连续向量按坐标的链式法则为

$$
p_\theta(x_1,\ldots,x_n)=\prod_{i=1}^n p_\theta(x_i\mid x_{\lt i}).
$$

这是精确的建模分解；用神经网络参数化每个条件分布，并不改变它。二值向量常写 $p_\theta(x_i=1\mid x_{\lt i})=\sigma(f_i(x_{\lt i}))$。顺序可选择；序列模型共享参数，以循环状态或因果注意力压掉为每个位置分别设参的开销。若每个位置用独立的小网络，参数量可能随维数平方增长；参数共享与结构假设换来泛化能力，也带来偏差。自回归可给精确似然、串行采样；离散支持用类别分布，连续支持可用高斯/混合高斯。生成一列 token 的“链式分解”与强化学习中一条轨迹的“策略分解”形式相像，但训练目标分别是条件密度与期望回报，不能互换。

## 6.3 隐变量：重要性采样与 ELBO

为释放计算的负担，引入隐变量 $z$：

$$
p_\theta(x)=\int p_\theta(x,z)\thinspace{}dz.
$$

积分通常难算。取任意提议分布 $q(z\mid x)$（最好接近后验），由 Jensen 得

$$
\log p_\theta(x)\ge
\mathcal L(\theta,q;x)
=\mathbb E_{Z\sim q(\cdot\mid x)}
\left[\log\frac{p_\theta(x,Z)}{q(Z\mid x)}\right]
=\mathbb E_q[\log p_\theta(x\mid Z)]
-\mathrm{KL}(q(Z\mid x)\Vert p_\theta(z)).
$$

精确恒等式为

$$
\log p_\theta(x)-\mathcal L(\theta,q;x)
=\mathrm{KL}(q(z\mid x)\Vert p_\theta(z\mid x)).
$$

$q$ 不是“真实后验”的同义词：固定 x 单独优化 q 可令 gap 趋零；用一套编码器 $q_\phi(z\mid x)$ 给每个样本摊销推断，则参数共享会限制近似质量。变分目标是 $\max_{\theta,\phi}$ 的联合问题。若 $q_\phi(z\mid x)=\mathcal N(\mu_\phi(x),\mathop{\mathrm{diag}}(\sigma_\phi^2(x)))$，重参数 $z=\mu_\phi(x)+\sigma_\phi(x)\odot\varepsilon$、 $\varepsilon\sim\mathcal N(0,I)$ 后，从样本路径对 $\phi$ 求导；这不等于离散隐变量也能这样做，后者常用 score-function 估计。ELBO 是下界，不自动等于对数似然；加权的 $\beta$-VAE 也不是未经修改的精确 ELBO。先修止于条件期望、Jensen 与基本自动微分即可读这一节。

## 6.4 显式且精确：可逆流

若 $x=f_\theta(z)$ 是可逆且光滑的双射，则

$$
p_\theta(x)=p_Z(f_\theta^{-1}(x))
\left|\det Df_\theta^{-1}(x)\right|
=\frac{p_Z(f_\theta^{-1}(x))}{|\det Df_\theta(z)|}.
$$

 NICE/RealNVP 用耦合层，使 Jacobian 为分块三角，行列式只需其中一个块的对角线；保持双射并交替交换坐标，可用多个简单层构造分布。奇偶自适应流则让变换方向配合训练或采样需求。这套变量替换要求同维实值可微双射；离散变量不能直接套用。流与 VAE 都学变换，但一个是精确可逆的似然，一个是带后验间隙的下界。把两者统称“似然模型”时要说清可计算程度。

## 6.5 只学样本或对抗信号：GAN

生成器 $G$ 把噪声映为样本，判别器 $D$ 区分真伪时，原始目标是

$$
\min_G\max_D\left\lbrace
\mathbb E_{X\sim p_{\mathrm{data}}}[\log D(X)]
+\mathbb E_{Z\sim p_Z}[\log(1-D(G(Z)))]
\right\rbrace.
$$

对固定 $G$，内层最优判别器为 $D^\ast(x)=p_d(x)/(p_d(x)+p_G(x))$（在二者都有合适的正密度时），代入后目标的最小值可写为 $-\log4+2\thinspace{}\mathrm{JSD}(p_d\Vert p_G)$。这里的内层必须取到最优，生成器优化的才是那个分歧；有限参数判别器与交替随机优化不自动实现此等价。GAN 的优势是不用显式算概率或归一化常数，缺点是训练目标的鞍点动态、模式覆盖与对支撑的敏感性。不同散度有不同的密度比/支撑行为；Wasserstein 对偶提供另一种积分概率度量。它不是“完全没有评价指标”，也不是只要换损失就必然稳定。生成器能力与判别器能力的比较属经验研究，不应写成定理。

## 6.6 能量与 score：归一化常数可以暂时消失吗？

能量模型 $p_\theta(x)=e^{f_\theta(x)}/Z(\theta)$，其中 $Z(\theta)=\int e^{f_\theta(x)}dx$ 是配分函数。精确似然的梯度是

$$
\nabla_\theta\mathbb E_{p_d}[\log p_\theta(X)]
=\mathbb E_{p_d}[\nabla_\theta f_\theta(X)]
-\mathbb E_{p_\theta}[\nabla_\theta f_\theta(X)].
$$

“两期望之差”很美，但第二项要从模型采样；用少量 MCMC 或对比散度截断采样，则通常有偏，有限步不自动消失。精确采到模型分布时才是精确梯度的无偏 Monte Carlo；持久链也要讨论混合、遍历性与初始化。把 CD-k 称为“渐近无偏但太贵”混淆了截断分布与真实模型分布。

定义 score $s(x)=\nabla_x\log p(x)=\nabla_x f(x)$；它不含 $Z(\theta)$，但只在 $p$ 可微且某向量场确有势函数时，才是合法 score。显式 score matching 在适当可积/边界条件下有

$$
J_{\mathrm{ESM}}(\theta)
=\tfrac12\mathbb E_{p_d}\Vert{}s_\theta(X)\Vert^2
+\mathbb E_{p_d}[\mathop{\mathrm{tr}}D s_\theta(X)]+\text{const}.
$$

这是对 score 的回归/微分恒等式，不表示每个数据点都是对数密度的局部极大点，“Hessian 迹判极大”的说法不成立。高阶导数的迹难算，去噪 score matching 更好用：给 $X$ 加条件高斯噪声， $X_\sigma=X+\sigma\varepsilon$，则 $\nabla_x\log p_\sigma(x\mid X)=-(x-X)/\sigma^2$，训练目标

$$
\mathbb E\Vert{}s_\theta(X_\sigma;\sigma)
+\varepsilon/\sigma\Vert^2
$$

与噪声预测 $\mathbb E\Vert\varepsilon-\varepsilon_\theta(X_\sigma;\sigma)\Vert^2$ 在参数化 $s_\theta=-\varepsilon_\theta/\sigma$ 下一致。它不显式求迹，但以回归精度换表示：低密度区、各分量间低密度带以及接近低维流形处，有限噪声与有限数据会让 score 很难学准；多噪声尺度退火可缓解，不是无条件解决。Langevin 动力学 $x\leftarrow x+(\eta/2)\nabla\log p(x)+\sqrt\eta\thinspace{}\xi$ 使用这个向量场；迭代次数与噪声日程决定采样质量，不是“知道 score 就能精确采样”。

## 6.7 连续时间：SDE、概率流与扩散的训练

扩散常从前向加噪写起：

$$
q(x_t\mid x_{t-1})=\mathcal N(\sqrt{1-\beta_t}\thinspace{}x_{t-1},\beta_t I),
\qquad
q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}\thinspace{}x_0,(1-\bar\alpha_t)I),
$$

其中 $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$。训练一个网络从 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon$ 预测 $\varepsilon$，常用目标为

$$
L_{\mathrm{simple}}(\theta)
=\mathbb E_{t,X_0,\varepsilon}
\Vert\varepsilon-\varepsilon_\theta(x_t,t)\Vert^2.
$$

它来自分层变分下界的加权/简化参数化，并非与未经加权的 ELBO 逐项恒等。前向马尔可夫链的逆过程也可用条件高斯写出，训练目标包含对不同噪声级 $t$ 的重建与 KL 项； $t$ 是人为设计的加噪指标，不是日历时间。这里的扩散与金融随机过程共享 Itô 工具，却不共享定价解释。

连续时间写为前向 SDE

$$
dx_t=f(x_t,t)\thinspace{}dt+g(t)\thinspace{}dW_t.
$$

在足够正则、边值可积等条件下，用边际 score 表示的反向时间过程和概率流为

$$
dx_t=\bigl[f(x_t,t)-g(t)^2\nabla_x\log p_t(x_t)\bigr]dt
+g(t)\thinspace{}d\bar W_t,
$$

$$
\frac{dx_t}{dt}=f(x_t,t)
-\tfrac12g(t)^2\nabla_x\log p_t(x_t).
$$

初末边际对应同一个 Fokker–Planck 演化；ODE 是确定性的概率流表示，样本路径通常不与原 SDE 逐路径相同。DDPM 的 $f=-\tfrac12\beta(t)x$、 $g=\sqrt{\beta(t)}$ 有收缩漂移；写成“纯噪声随机游走也自动趋于纯高斯”缺少必要条件。DDIM 与概率流的关系也要固定 schedule、参数化与连续极限：在一致离散化下可对应，不能把每个有限步实现都称精确同一 ODE。

离散 token 没有普通 Jacobian 变量替换；连续 score 也不是离散概率比。有限状态可用连续时间 Markov 链（CTMC）和类别概率的比值学习生成速率，这是另一路线，不能直接照搬实空间扩散公式。先不必掌握全部离散理论；知道离散/连续支持的分界比背“统一公式”重要。

## 6.8 评价、开放问题与金融读者的边界

负对数似然/每维比特衡量概率模型对被选数据的编码代价；ELBO 还含近似间隙。FID 等样本指标把样本送到固定特征表示后比较均值和协方差，并不判断潜因子含义或生成机制；IS、FID、KID、人类偏好与任务成功率也不是同一对象。FID 的 Inception 特征与分布假设影响数值，不能因一项指标领先就断言“真正理解”。GAN 的鞍点、score 的边界条件、ODE 似然中的散度积分、扩散少步生成误差等，都是具体问题；没有“所有模型最后是同一个方程”的总定理。若讨论金融应用，需另行指定数据、损失、回测与可分性；隐变量 $z$ 不当然代表风险因子，概率流也不当然满足无套利或鞅条件。金融数学带来的资产定价直觉是候选工具，不是本章已验证结论。

## 自检

1. 说明 $-\mathbb E\log p_\theta$、交叉熵与 KL 的差别。为什么样本数固定后最小化它们可以方向一致，数值却不同？
 2. 从 Jensen 推 ELBO，并证明 gap 是 $q\Vert p_\theta(\cdot\mid x)$ 的 KL。为什么能在每个 $x$ 单独选择任意 $q$ 时达到上界，却仍不等于用编码器最大化精确似然？
3. 写出一个耦合层的 Jacobian 行列式结构。流与 VAE 在似然精确性上的差别是什么？
4. 在固定生成器下求 GAN 最优判别器。为什么把判别器提前截断，不能说生成器在最小化已代入的 JSD？
5. 由 $\int p\thinspace{}s_\theta$ 的分部积分推 ESM 恒等式；说明边界项与“数据点是局部极大”的误读。
6. 条件高斯去噪目标为何可化为 score 回归？噪声 $\sigma$ 过大或过小时各会损失什么信息？
7. 写出概率流 ODE 与前向 SDE 的关系。为什么不把反向 SDE 的漂移称为“金融风险价格”？离散 token 的扩散最少要改哪两件事？

> 可把 [SDE 选读](03-control-hjb.md) 中的生成元与本章对照；不要把工具同形当作应用前提已经满足。读完后回到 [07 章](07-reinforcement-learning.md)，看另一条完全不同的期望回报主线。
