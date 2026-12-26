# 09　后训练：模仿、偏好与可验证奖励

> 原稿线索：《后训练配方回顾》《CS336_课程总结_完整版》《苏格拉底式自检》。前两份含播客/课堂口述与作者补写，第三份是未校答案。本章只保留可自行推导的部分；模型排名、发布时间、参数量与“史上首次”等说法需回技术报告，不在此定论。

## 9.1 先把名字分开

**预训练**通常指在大规模语料上做自回归下一词预测；**SFT（监督微调）**在成对指令—回答或示范轨迹上继续做条件似然；**偏好优化**利用人类/模型对回答的比较；**RLVR**用程序化验证器或规则给回答奖励；**GRPO**是一种组内相对优势估计与策略优化算法，不是奖励来源。中间继续训练、退火数据与数据混合常被合称 mid-training；把它划入预训练还是后训练是命名约定，不是数学定理。也不存在靠本章就能确认的“所有模型统一的五阶段时间表”。

后训练数学里至少有四个不同的分布：当前策略 $\pi_\theta$、采样时的旧策略 $\pi_{\mathrm{old}}$、KL 锚定的参考策略 $\pi_{\mathrm{ref}}$、教师策略 $\pi_{\mathrm{teacher}}$。它们扮演的角色不同，不能因为在某些配方里初始化相同就视为永远相等。

## 9.2 SFT 在优化什么？

给定输入 $x$ 与示范回答 $y=(y_1,\ldots,y_T)$，自回归模型分解为

$$
\pi_\theta(y\mid x)=\prod_{t=1}^T
\pi_\theta(y_t\mid x,y_{\lt t}).
$$

SFT 最小化 $\mathbb E[-\sum_t\log\pi_\theta(y_t\mid x,y_{\lt t})]$，等价于在示范分布上最小化前向交叉熵。它教的是条件模仿，不直接最大化任务成功概率；一个似然很高的回答仍可能事实错误。示范覆盖、去重、标签质量与在哪些 token 上计损失（是否只对回答部分计）都影响结果。SFT 可以塑造格式和习惯，却不能保证 RL 有奖励可利用，也不能保证学会示范里没有覆盖的能力。

## 9.3 RLHF：奖励模型与 KL 正则

偏好数据写成 $(x,y_w,y_l)$，表示在 $x$ 下 $y_w$ 比 $y_l$ 更受偏好。Bradley–Terry 模型假设

$$
\Pr(y_w\succ y_l\mid x)
=\sigma\negthinspace{}\left(r_\phi(x,y_w)-r_\phi(x,y_l)\right),
\qquad \sigma(z)=\frac{e^z}{1+e^z}.
$$

奖励模型常以负对数似然训练：

$$
\mathcal L_{\mathrm{RM}}(\phi)=-
\mathbb E\negthinspace{}\left[\log\sigma\negthinspace{}\bigl(r_\phi(x,y_w)-r_\phi(x,y_l)\bigr)\right].
$$

这只是一种偏好似然模型。偏好循环、位置偏差、标注者分歧与奖励模型对分布外回答的外推，都不被这个假设自动解决。奖赏一个代理目标 $r_\phi$ 也不等于人类真正的效用；把策略优化得太猛会出现奖励钻空子、重复讨好、校准变差等过优化问题。KL 正则是控制偏离参考模型的一种手段，不是正确性证明。

固定 $x$ 与冻结的奖励函数 $r(x,y)$，采用策略 $y\sim\pi_\theta(\cdot\mid x)$ 后，最小化

$$
J(\theta)
=\mathbb E_{x\sim D}\Bigl[
\mathbb E_{y\sim\pi_\theta(\cdot\mid x)} r(x,y)
-\beta\thinspace{}\mathrm{KL}\negthinspace{}\left(\pi_\theta(\cdot\mid x)\middle\Vert\pi_{\mathrm{ref}}(\cdot\mid x)\right)
\Bigr].
$$

这里期望在 $x\sim D$ 外、 $y\sim\pi_\theta$ 内；KL 依赖 prompt $x$，不能随手漏掉外层期望。也可以写成最小化期望负奖励加 KL，或约束 $\mathbb E_x\mathrm{KL}\le\epsilon$ 后用拉格朗日乘子得到正正则；此时乘子是否可解释为预算的边际价格，要看约束的凹凸性、强对偶与所用对偶形式，不能只见到 $\beta$ 就称“影子价格”。

因为 $\log\pi_\theta(y_{\le T}\mid x)=\sum_t\log\pi_\theta(y_t\mid x,y_{\lt t})$，对自回归分布有链式 KL 分解：

$$
\mathrm{KL}(\pi_\theta\Vert\pi_{\mathrm{ref}})
=\mathbb E_{y\sim\pi_\theta}\negthinspace{}\left[
\sum_{t=1}^T
\log\frac{\pi_\theta(y_t\mid x,y_{\lt t})}
{\pi_{\mathrm{ref}}(y_t\mid x,y_{\lt t})}
\right].
$$

所以终局奖励可以只加一次，而每个 token 贡献一项 KL；实现时若把末 token 的 KL 又塞进终局奖励，就会重复计。若问题本身只给终局标量奖励，这是最自然的写法；若另设计过程奖励或中途终止，应明确每一项属于奖励还是正则，不可用一句“逐 token KL”含混过去。

### 闭式最优策略

为简化，取有限序列空间、 $r$ 与 $\beta>0$ 固定，并保证所需 KL 有限。对每个 $x$ 做变分：

$$
\max_{\pi(\cdot\mid x)}
\thickspace{}\mathbb E_{\pi}[r(x,y)]
-\beta\thinspace{}\mathrm{KL}(\pi\Vert\pi_{\mathrm{ref}}).
$$

令 $Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)$。一阶条件或直接配方得

$$
\pi^\ast(y\mid x)=
\frac{\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)}{Z(x)}
=\pi_{\mathrm{ref}}(y\mid x)
\frac{\exp(r(x,y)/\beta)}{Z(x)}.
$$

最优值为 $\beta\log Z(x)$；并且

$$
\beta\thinspace{}\mathrm{KL}(\pi\Vert\pi^\ast)
=\beta\thinspace{}\mathrm{KL}(\pi\Vert\pi_{\mathrm{ref}})
-\mathbb E_\pi r+\beta\log Z.
$$

因此固定 $x$ 的原目标等价于最小化相对 $\pi^\ast$ 的 KL。这个结论说明带完整 KL 惩罚的奖励最大化是一个“指数倾斜”问题；它不说明有限样本的 PPO/GRPO 一定到达该解，也不把 $\pi_\theta$ 已参数化好的语言模型自动变成可计算 $Z$ 的表格策略。这里 $Z$ 是对所有可能回答求和，通常不可算；下面 DPO 的关键是它能消掉。

## 9.4 DPO：把最优关系代回偏好似然

对每个 $x$ 解出奖励：

$$
r(x,y)=\beta\log\frac{\pi^\ast(y\mid x)}
{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
$$

用候选策略 $\pi_\theta$ 表示隐式奖励

$$
\widehat r_\theta(x,y)
=\beta\log\frac{\pi_\theta(y\mid x)}
{\pi_{\mathrm{ref}}(y\mid x)}.
$$

把它代入 Bradley–Terry 概率， $y_w-y_l$ 的差中 $\beta\log Z(x)$ 抵消：

$$
\Pr_\theta(y_w\succ y_l\mid x)
=\sigma\negthinspace{}\left(
\beta\left[
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right]\right).
$$

记 $z_i=\log\pi_\theta(y_i\mid x)-\log\pi_{\mathrm{ref}}(y_i\mid x)$，直接偏好优化损失为

$$
\mathcal L_{\mathrm{DPO}}(\theta)=-
\mathbb E_{(x,y_w,y_l)}\log\sigma\negthinspace{}\bigl(\beta z_w-\beta z_l\bigr).
$$

它是用偏好对训练的离线分类替代损失。省略的 $\log Z(x)$ 只依赖 prompt，在比较两个回答时消失，因此不必显式估计配分函数。代价是必须接受 BT 形式、偏好数据覆盖与参考模型选择；隐式奖励只在“加一个只依赖 $x$ 的函数”意义下识别，不能称恢复了唯一绝对奖励。DPO 也不是“用闭式最优策略直接训练”的在线奖励最大化：把 $\pi_\theta$ 代入强制的偏好似然只是构造替代目标，实际优化的是上式，不等于每一步都采样并满足 KL 惩罚。

## 9.5 RLVR、GRPO 与“推理”从哪里来？

当奖励可由确定规则（答案匹配、单元测试、格式约束等）自动给出时，可以用 $r(x,y)$ 接目标，后用 PPO、GRPO 等优化。它增加了可扩展的监督信号，但“可验证”不等于“不可钻空子”：测试覆盖不足、错误推理碰巧得到正确答案、把检查器格式当目标、对未覆盖输入的泛化，都是可能失败点。奖励若是学习到的奖励模型，其偏差会进入策略；若是程序，偏差变成规格与覆盖问题。两类奖励都不能替代独立评估。

GRPO 的原始形式不训练独立 critic，而是对同一 prompt 采一组 $G$ 个回答，利用组内相对奖励作优势估计，仍可保留重要性比率、clip 与相对参考策略的 KL。它改的是优势估计与计算图，不是把最终奖励变成“可微的奖励模型”。组内均值把当前采样奖励包含进来；只有适当留一或构造不依赖当前动作的基线，才有通常的无偏降方差论证。原始 GRPO 的标准化、长度归一、剪裁与多种变体混在一起常被误传。第08章已逐支推导 clip，说明为何“在线所以 clip 永远不生效”是错的；下面把它放回组奖励，检验“全对或全错会被放大”的误读。


### 组内优势、归一与 clip

把一次更新拟在旧策略 $\pi_{\mathrm{old}}$ 采得的批次上做。对同一个 prompt $q$ 采 $G$ 个回答 $o_1,\ldots,o_G$，获得组奖励 $r_1,\ldots,r_G$。为了手算清晰，本节先采用总体标准差的记号

$$
\bar r=\frac1G\sum_{i=1}^G r_i,\qquad
s_r=\sqrt{\frac1G\sum_{i=1}^G(r_i-\bar r)^2},\qquad
\hat A_i=
\begin{cases}
\dfrac{r_i-\bar r}{s_r},&s_r>0,\cr
0,&s_r=0.
\end{cases}
$$

原始 GRPO 的组内优势是这一 z-score；实际库可能采用无偏样本标准差、给分母加微小常数或按组奖励而非序列奖励计算。它们会改变尺度与数值边缘行为，但“全同奖励不提供相对信号”的结论只依赖于分子为零，并不会因换算成无偏标准差而变成放大。这里的优势对同一回答的各 token **相同**，没有独立的 learned critic，也没有在 token 上做 GAE。

对二值奖励，设 $p$ 是组内正确比例。由上式，正确样本的标准化优势为 $+\sqrt{(1-p)/p}$，错误样本为 $-\sqrt{p/(1-p)}$， $0\lt p<1$。例如 8 个样本中 7 对 1 错时，正确项约 $+0.378$，错误项约 $-2.646$；4 对 4 错时为 $\pm1$。少数派项的优势绝对值更大，是零均值重新定标的结果，不是奖励总和被放大。若全对或全错，组内奖励完全相同、 $s_r=0$，按上式优势为零；不先处理分母时 $0/0$ 根本没有定义。接近全同但有离群项时，小标准差让离群项得到更大的标准化幅度；同时所有项都除以同一尺度。若标准差是数值误差而非稳定信号，更新可能不稳，这属于估计方差与数值实现的问题，不是“全对或全错被放大”的定理。

GRPO 目标可写为最大化

$$
\begin{aligned}
J_{\mathrm{GRPO}}(\theta)
&=\mathbb E_{\substack{q,\ \lbrace{}o_i\rbrace_{i=1}^G\sim\pi_{\mathrm{old}}(\cdot\mid q)}}\Bigg[
\frac1G\sum_{i=1}^G\frac1{|o_i|}\sum_{t=1}^{|o_i|}\Big(
\min\bigl(\rho_{i,t}(\theta)\hat A_i,\thinspace{}
\mathop{\mathrm{clip}}(\rho_{i,t}(\theta),1-\varepsilon,1+\varepsilon)\hat A_i\bigr)\cr
&\hspace{45mm}-\beta D_{i,t}(\theta)
\Big)\Bigg],
\end{aligned}
$$

其中 $\rho_{i,t}(\theta)=\frac{\pi_\theta(o_{i,t}\mid q,o_{i,\lt t})}{\pi_{\mathrm{old}}(o_{i,t}\mid q,o_{i,\lt t})}$， $D_{i,t}$ 是在同一前缀处对冻结的 $\pi_{\mathrm{ref}}$ 计算的 KL 项或逐 token 估计。原始形式保留 PPO 式的概率比、clip 与 KL 惩罚；去掉的是独立 value network 及 GAE，不是“去掉全部方差控制”或“去掉全部稳定性机制”。 $D_{i,t}$ 若采用 k3 型估计，它是非负的估计器而非每个前缀的真实 KL 数值；权重、符号与常数要按实现核对。DAPO、Dr.GRPO 等会改 token 级优势、归一或损失聚合，不能把这些变体的公式倒灌给原始形式。

长度归一需要单独审计。若固定已采样的回答、忽略 clip 与 KL，则 $\theta=\theta_{\mathrm{old}}$ 处每个 token 在梯度里的样本系数含 $\hat A_i/(G|o_i|)$：同一回答内按长度取平均，组内每个回答权重相同。与逐 token 求和相比，这种平均改变了不同长度回答的权重。负优势时，长回答的每个 token 承受的压低梯度较温和；但正优势时同样被除以长度，不能笼统推出“GRPO 奖励长回答”。净长度效应还取决于各前缀的对数似然梯度大小、KL 与 clip。Dr.GRPO 等对其偏差的分析与修正有特定目标口径，是变体动机，不是原始目标内必现的代数定理。

对同一批数据再更新时， $\rho_{i,t}=1$ 只在采样参数与当前参数相等时成立。新采样的在线首步可能满足它，多 epoch 或异步更新后并不满足；相反， $A_i=0$ 时无论比率如何，该样本此分支的梯度都为零。这两句话合起来，才说明为什么“在线所以 clip 永不生效”和“全同奖励靠标准差放大”都读错了条件。

以近期推理模型为例的配方常写 SFT、规则奖励、组相对优化、拒采与蒸馏；不同技术报告的具体顺序、数据和消融并不相同，课堂口述不能代替报告。本章可以确认的是：标量奖励产生策略梯度信号，GRPO 是估计该信号的一种方式，KL 与 clip 是稳定化机制；“由此推理必然涌现”超出这些公式能证明的范围。

## 9.6 蒸馏：学生轨迹与教师分布

把强模型或领域专家的知识转到学生，可以监督其输出，也可最小化分布差异。学生按自身策略采样 $y\sim\pi_\theta$ 时，最小化逐 token 的**反向** KL

$$
\mathbb E_{y\sim\pi_\theta}\negthinspace{}\left[\sum_t
\mathrm{KL}\negthinspace{}\bigl(\pi_\theta(\cdot\mid x,y_{\lt t})
\Vert\pi_{\mathrm{teacher}}(\cdot\mid x,y_{\lt t})\bigr)\right]
$$

会鼓励学生集中到教师的高概率模式，但可能牺牲对教师其他模式的覆盖。若用教师轨迹并最小化 $\mathrm{KL}(\pi_{\mathrm{teacher}}\Vert\pi_\theta)$，则更偏向覆盖。两者的 mode-seeking/coverage 倾向还受温度、样本覆盖与优化影响，不能把“反向 KL 一定更好”当结论。材料中转述的 MOPD 采用多领域专家、学生自身轨迹、逐 token 对齐对应教师并可与 RLVR 叠加，这类方案属于需回原报告核对的前沿假说；在未得到独立复现前，应写成“据报道/该方案设计”，不能称业界共识。逐 token 教师的选取若依赖 prompt 或阶段，需要明确路由规则；否则同一个 token 的教师不一致，目标本身就不清楚。

## 9.7 一张审计表

| 问题 | 必须核对的对象 |
| --- | --- |
| 这是 SFT、偏好优化还是 RL？ | 数据来自示范、离线比较，还是策略采样；是否优化期望奖励 |
| KL 的方向、参考对象与权重 | $\pi_\theta\Vert\pi_{\mathrm{ref}}$； $\pi_{\mathrm{old}}$ 只用于比率；乘子是正则系数还是约束对偶 |
| 奖励来自哪里？ | RM、规则、人类、过程监督；数据范围和验证器盲区 |
| 优势怎么估计？ | return、baseline、组均值、critic、GAE；是否依赖当前动作或含自身奖励 |
| clip 与复用的对象 | $\pi_{\mathrm{old}}$ 何时冻结、同一批数据更新几次、 $r$ 是否仍为 1 |
| 结论的证据 | 原始技术报告、独立设置与置信区间；课堂口述/播客应标来源类型与时点 |

## 自检

1. 写出 RLHF 的目标，解释 $\beta$ 下 KL 三项期望的范围，并用逐 token 链式分解说明终局奖励为什么只加一次。
2. 从一阶条件推出 $\pi^\ast\propto\pi_{\mathrm{ref}}e^{r/\beta}$ 与最优值 $\beta\log Z(x)$。 $Z$ 难算妨碍了什么，又不妨碍什么？
3. 从 $\pi^\ast$ 反解 $r$，推出 DPO 损失。哪一步用了 BT 假设？为什么 $\log Z(x)$ 能消掉，却在隐式奖励中留下不可识别性？
4. RLVR 的验证器给出高奖励，为什么仍需担心奖励攻击？分别举数学答案匹配和代码单元测试的一个例子。
5. 反向 KL 与正向 KL 在教学行为上的差异是什么？为什么不能凭一条公式断言蒸馏一定提升能力？
6. 对原稿的三处错误给修正：目标 KL 漏期望、末 token KL 重复、把全同奖励组说成被标准差放大。

> 算法推导见 [08 章](08-policy-gradient-ppo.md)；数据与新闻类断言的来源审计见 [资料说明](../sources/README.md)。本章不构成投资建议。
