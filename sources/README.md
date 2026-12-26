# 来源、取舍与思考题索引

> 审计基准日：2026-12-26。本文件是编辑溯源，不是把原笔记中的说法提升为权威。原始 Markdown **不随本仓库分发**；下文“原稿 L…”指重写前工作区原件的行号，会随后续编辑失效，仅作本次审计记录。

## 1. 这次重写用了什么、没发布什么

- **原稿**：工作区根目录 30 个 Markdown 文件，主题包括概率/优化短笔记、HJB 与滤波长笔记、神经网络与生成模型课程笔记、强化学习及后训练笔记。逐篇只读审计后，在独立目录重写为 [10 章正文](../book/README.md) 和 [附录 D](../book/appendix/D-math-notes.md)。原稿未被覆盖或删除，以保留可回溯证据。
- **WorkBuddy 版 finmath-to-ai**：作为待审初稿阅读，不把它当权威。它把来源年代不同、先修依赖不同的材料堆成多卷，并保留不少未经证明的口号。此仓库沿用项目名，采用新目录与新章节；旧稿另存于工作区的 finmath-to-ai.workbuddy-v0.1 备份，未纳入本次发布。不是在该旧稿之上改标题。
- **外部材料**：原笔记含课程/访谈/播客的二手学习记录，部分表述与公开教材接近。本仓库不转载原笔记全文，不把二手转述冒充讲者逐字原话或官方作业；具体题目和答案若未对照一手版本，不作为定论。文末列少量继续阅读入口，未把它们声称为本稿的逐条脚注。
- **为何不发布原稿**：原件混合个人草稿、编辑标记、未复核算法/公式、可能的受限转录与失效的前沿判断。先发布经审阅的重写文本、代码和来源映射，比把私人笔记直接压缩成“教材”更负责。私有原件如需公开，仍须单独做版权、隐私与事实核查。

## 2. 30 篇原笔记到新章的落位

“重写”不等于逐句转抄；“采用”指将问题、直觉或例子改写进正文；“未收”不等于永久弃用，也不意味着其余每一句都获验证。

| 原笔记 | 主题 | 新章/附录 | 处理 |
|---|---|---|---|
| [遍历性.md] | Markov 链不变分布、时间平均与空间平均 | [01](../book/01-ergodicity.md) | **重点重写**。保留双状态漏水链、周期/可约、采样与金融场景线索；纠正周期链的平稳说法，强调时变核另验 |
| [随机游走.md] | 独立增量、方差 $n$、缩放 | [01](../book/01-ergodicity.md)、[附录 D](../book/appendix/D-math-notes.md) | 改写为随机游走不是弱平稳的例子；D 补二阶矩、Donsker 的有限方差条件 |
| [平稳性—3个数学对象.md] | 严/弱平稳、Markov 平稳、KKT 驻点 | [02](../book/02-stationarity-and-optimality.md) | 重写三者定义的逻辑类型；不沿用“共同本体/周期链无唯一平稳分布”的强说法 |
| [KKT条件平稳性与时序平稳性.md] | 同词异义 | [02](../book/02-stationarity-and-optimality.md) | 吸收“优化驻点≠随机过程平稳”；给出条件的区别 |
| [KKT的约束与最优值关系.md] | KKT、强对偶 | [02](../book/02-stationarity-and-optimality.md) | 重写四组条件、约束规范、对偶间隙；约束变等式不等于强对偶 |
| [Hessian矩阵：拉格朗日函数二阶导或组合优化中二次目标的二阶导.md] | Hessian/二次型 | [02](../book/02-stationarity-and-optimality.md) | 推导 QP 的梯度/Hessian，讨论约束二阶条件；D 不重复整章 |
| [11.27研究生数学补充.md] | 研究生数学：优化、QP、Markov、DP 等 | [02](../book/02-stationarity-and-optimality.md)、[07](../book/07-reinforcement-learning.md)、[附录 D](../book/appendix/D-math-notes.md) | 收入 Hessian/KKT 部分；删去 PSD⇒全局最优/唯一的过强断言；原稿其余部分不一并灌进正文 |
| [11.27工作数学补充.md] | 工作数学：RL 回报、Bellman、优势等 | [07](../book/07-reinforcement-learning.md)、[08](../book/08-policy-gradient-ppo.md)、[附录 D](../book/appendix/D-math-notes.md) | 统一奖励时点/终止式；重写 GAE 和随机逼近；不把每条相似方程都说成同一证明 |
| [协方差等价展开式.md] | 协方差展开、极化、内积 | [附录 D](../book/appendix/D-math-notes.md) | 作为概率先修重写，联系条件期望、 $L^2$ 几何 |
| [相关系数为-1协方差表达推导.md] | 完全负相关 | [附录 D](../book/appendix/D-math-notes.md) | 重写 ρ=−1 与完全负仿射关系；标出有限方差/非退化条件 |
| [有限差分与变差.md] | 差商、二次变差、布朗路径 | [附录 D](../book/appendix/D-math-notes.md)、[03](../book/03-control-hjb.md) | 取二次变差/缩放直觉；不沿用无条件“任意路径都有稳健变差”的说法 |
| [有限差分和卷积-定义和用途.md] | 差分、卷积、热核 | [附录 D](../book/appendix/D-math-notes.md)、[03](../book/03-control-hjb.md) | 保留生成元/热核联系；离散化稳定条件限定到显式格式例子，卷积限定适用域 |
| [路径不可算，统计量可算.md] | 路径空间、统计量、适应性 | [附录 D](../book/appendix/D-math-notes.md)、[03](../book/03-control-hjb.md) | 改为可测、可料与信息集的严谨提醒；不转成“无法定价/必然可预测”的口号 |
| [时齐性.md] | 时齐核、半群、生成元 | [03](../book/03-control-hjb.md)、[04](../book/04-belief-and-filtering.md)、[附录 D](../book/appendix/D-math-notes.md) | 区分时齐单参半群、时变双参族与算法迭代；“不含显式 t”不是充分判据 |
| [PDE是什么.md] | PDE、HJB、AS、与 RL 对照 | [03](../book/03-control-hjb.md)、[附录 D](../book/appendix/D-math-notes.md) | 吸收 HJB/ODE-PDE 分类；纠正温和存在性/库存连续-跳跃矛盾；金融 PIDE 只作有条件的边界 |
| [随机微分方程-SDE.md] | Itô SDE、生成元、Feynman–Kac、控制 | [03](../book/03-control-hjb.md)、[附录 D](../book/appendix/D-math-notes.md) | 重写一维/多维区别、扩散与受控 SDE；不称“最一般 SDE”，不承诺 Euler–Maruyama 永远可用或首选 |
| [随机最优控制-HJB(Hamilton–Jacobi–Bellman equation).md] | HJB、最优控制、黏性解 | [03](../book/03-control-hjb.md) | 重写对(p,M)的凸/凹、终值/无穷期、验证定理和比较原则；H 非线性不是值函数非凸的借口 |
| [控制过程和策略-受控SDE.md] | 受控 SDE、策略 | [03](../book/03-control-hjb.md) | 吸收适应策略、生成元下的反馈控制；跳过程等不在这一扩散式内自动覆盖 |
| [信念的动力学–从滤波到半群.md] | 滤波、Zakai、Kushner–Stratonovich、半群 | [04](../book/04-belief-and-filtering.md) | 重写观测信息、Cov 增益、未归一化与归一化两条路线、有限维特例；不把任意滤波都叫压缩半群 |
| [动力学与思考–行动-信念.md] | 控制—观测循环、信息、对偶控制、金融系统 | [04](../book/04-belief-and-filtering.md)、[10](../book/10-transfer-boundaries.md) | 保留“控制可改变信息”的桥；限定对偶控制、LQG/卡尔曼、信念 HJB 的维数；金融应用不冒充实证 |
| [12.17总结.md] | 作者对数学约定的自校 | [03](../book/03-control-hjb.md)、[04](../book/04-belief-and-filtering.md) | 作为纠错基准：日历/剩余、成本 inf/收益 sup、生成元/非线性 HJB、半年群/双参数；未把文末残片或未决滤波协方差写法当定论 |
| [神经网络课程 杰弗里辛顿 Neural Networks 2012.md] | Hinton 2012 课程学习笔记与自检 | [05](../book/05-neural-networks.md) | 保留 BP、softmax/CE、正则与能量模型的教学主线；不以“RBM 已淘汰”等绝对化历史判断替代机制；答案标为后加/非逐字 |
| [使用第一性原理方法理解深度学习.md] | 从先验、核、梯度到 scaling | [05](../book/05-neural-networks.md) | 清楚区分随机宽网络先验、训练后特征与 NTK；纠正“先验即已训练猫耳检测器”等；不把特定缩放指数说成普适定理 |
| [深度生成模型.md] | CS236 2023 深度生成模型 18 讲笔记 | [06](../book/06-generative-models.md) | 重排为密度→变分→流/GAN→能量/score→扩散→评估；纠正 CD “无偏”、ESM 逐点极大、去噪 score 差一、ELBO 单调等；离散扩散仅指出正确对象类型 |
| [强化学习的过去、现在与未来.md] | RL 访谈/概览 | [07](../book/07-reinforcement-learning.md) | 只保留可核的 MDP/探索/函数近似等主线；访谈为二手，模型时效性不作定理 |
| [PPO解读.md] | PPO 目标、clip、KL | [08](../book/08-policy-gradient-ppo.md) | 从概率比重推目标、手算 clip 反应；区别 TRPO 信赖域、固定 KL 罚、PPO clip；“首步 clip 无用”限定为比率未偏离时 |
| [奖励模型.md] | 奖励模型、偏好与 KL | [09](../book/09-posttraining.md) | 重写 BT 偏好、奖励模型近似与优化对象；不把逐 token KL 当偏好奖励模型，不把 RM 当真理 |
| [后训练配方回顾.md] | 后训练流程、偏好优化、RLVR 等播客式回顾 | [09](../book/09-posttraining.md) | 只取稳定目标与推导；自拟问题不升格为论文结论；MOPD 等作为材料转述的前沿假说，未给无据的首次/性能声明 |
| [CS336_课程总结_完整版.md] | Stanford CS336 课程总结：SFT/RLHF/DPO/RLVR/GRPO | [09](../book/09-posttraining.md) | 收入 KL 闭式、DPO 替代损失、GRPO 无 critic 保留 clip/KL；纠正全对/全错组被 std 放大、value baseline 引入偏差等；不把多模态/推理系统当后训练前置 |
| [苏格拉底式自检.md] | 后训练 15 组自检与问答 | [08](../book/08-policy-gradient-ppo.md)、[09](../book/09-posttraining.md) | 核实内容实为 CS336 后训练诊断问答，而非通用方法论；按主题重编，补全残缺题干，纠正 Q15、Q13、Q8 等；不复制内联 SVG/逐字问答 |

注：表中工作区原件名保留原始中文与扩展名，便于回查；它们不是本仓库链接，未随仓库发布，因此没有加相对链接。

## 3. 显式思考题索引

这里只计能稳定识别为“作者出题/自问”的内容；普通编辑性设问、标题中的问句和未验证标记不计。原稿答案的质量不一，**本仓库自检题是重编的，不复刻原题答案**。

| 原笔记 | 题面（工作区原稿行号） | 答案与边界 |
|---|---|---|
| 11.27研究生数学补充.md | L606–623：编号 1–6，其中第 6 项只是口径注记，实质 5 题 | 各题后紧接作答（L607、610、613、616、619、623）；含作者自标待核项，不整段照搬 |
| PDE是什么.md | L39–44：3 题 | 总解 L48–112；HJB/AS 分类改编进 03，具体错误查第 4 节 |
| 随机微分方程-SDE.md | L50–53：2 个主题（第 2 题含 2.1–2.3） | L57–181；不沿用“所有扩散的路径律都叫 Wiener 测度”等 |
| 11.27工作数学补充.md | L715–733：RL 自检 Q1–8 | L737–1054；奖励下标、GAE 望远镜、折扣/终止等重写进 07 |
| 强化学习的过去、现在与未来.md | L285–289：访谈后自检 Q1–2 | L294–328；作为问题线索，不当作受访者原话 |
| 神经网络课程 杰弗里辛顿 Neural Networks 2012.md | L1029–1042：7 题（文献中列题数/主题不能用“五问”含糊概括） | L1046–1207 为后加答案，不一定是讲者原话；机制题进 05 |
| 使用第一性原理方法理解深度学习.md | L345–407：系列自检题，原报告核对为 31 道（末尾残片不计） | 后有补充答案，非讲者逐字；核/NTK/先验混淆进 05 的说明与自检 |
| 深度生成模型.md | L4687–4794：29 道自拟题，**非 CS236 官方作业** | L4800–5683；只重编主题，修正见第 4 节；不复制题目与图形 |
| 后训练配方回顾.md | 自拟问题与回答（原报告核对为 7 题；题面不据行号碎片引用） | 结合课程笔记重写为 09 的 KL/Gibbs/DPO/GRPO 等；未被一手论文核实的说法标不确定 |
| 苏格拉底式自检.md | 后训练 15 组题（Q1–Q15）；编号/子题在原稿中有错位、残句 | 原回答有自相矛盾；09 改写成主题自检，08 补“首步”“在线/复用”“优势符号”反例 |

其余原笔记没有可稳定识别为作者显式编号思考题的内容。原文有些“要不要补一节”的编辑提议，不冒充习题。教材/课程自己公开的习题与评估体系应查一手材料；本索引不是官方题集。

## 4. 主要纠错与降级记录

| 原稿线索 | 新稿处理 |
|---|---|
| 平稳性—3个数学对象 L13：周期 swap 链有唯一平稳分布，却被同时写成分布收敛/无平稳等 | [01](../book/01-ergodicity.md)、[02](../book/02-stationarity-and-optimality.md)：换位链的 π=(1/2,1/2) 唯一；分布周期振荡。有限不可约保证唯一平稳，不保证从每个初态收敛；另需 primitive/非周期等 |
| 11.27研究生数学补充 L166–176：PSD 当 QP 最优的充要条件等 | [02](../book/02-stationarity-and-optimality.md)：凸 QP 的适当约束规范/强对偶给最优性；非凸问题 KKT 非全局证书；二阶条件要看切空间/约化 Hessian |
| 12.17总结混用日历 t 的 inf/成本与剩余 τ 的 sup/收益、Nisio 半群 | [03](../book/03-control-hjb.md)：固定一种约定；日历终值 g、剩余初始值 g；非线性 HJB 一般不是线性半群，受控时变问题用双参数族；黏性解需比较原则 |
| SDE/控制笔记中“最一般”“永远 Euler–Maruyama”；PDE 笔记把 Picard–Lindelöf 当大范围温和解条件 | [03](../book/03-control-hjb.md)、[附录 D](../book/appendix/D-math-notes.md)：标维数与正则条件；一般 SDE 的 Euler 强阶常为 1/2，非“任意系数永远可靠”；库存 ±1 跳不作纯扩散连续路径 |
| 11.27工作数学补充的奖励时点/GAE“望远镜消掉” | [07](../book/07-reinforcement-learning.md)：统一 $R_{t+1}=r(S_t,A_t,S_{t+1})$， $\sum\delta$ 保留价值边界项；近似 critic 与精确 critic 的偏差/方差分开 |
| 后训练材料：“state-only/action-dependent baseline 引入偏差”“GRPO 全对全错组会被 std 放大”“value baseline 引入偏差” | [08](../book/08-policy-gradient-ppo.md)、[09](../book/09-posttraining.md)：state-only 不改期望，动作依赖的 $A$ 本身正当；GRPO 组均值含自身也不自动无偏；σ=0 时组内归一不产生学习信号（数值实现须防 0/0），小 σ 不是整体放大 |
| 苏格拉底式自检 Q4 把 Gibbs 形式称“DPO 闭式”，Q5 长度/std 归一化断言过强，Q8 终局式错位，Q13 把首次 clip 不生效误读为无梯度，Q15 与前文矛盾 | [08](../book/08-policy-gradient-ppo.md)、[09](../book/09-posttraining.md)：π* 是 KL 正则策略最优解；DPO 是代入 BT 的离线替代损失；组内归一/长度归一可能改变偏差与梯度权重；首次 ρ=1 不触发 clip 但梯度通常非零；全同奖励无信号 |
| 深度生成模型：CD 说成无偏、ESM 推逐点极大、score 与任意向量场等价、去噪与 score 差一、ELBO 随步数单调、离散 score 直接套实空间 Jacobian | [06](../book/06-generative-models.md)：CD-k 有偏、ESM 给出平均方程、score 是潜势梯度、目标权重/参数化差要校正、ELBO 是界/训练目标不承诺单步单调、离散用 CTMC/概率比而非实空间漂移 |
| Hinton 笔记的“感知器失败仅因没隐藏层”“softmax+CE 解决所有梯度消失”“RBM 已淘汰”等 | [05](../book/05-neural-networks.md)：只保留条件化机制与例子；不以绝对历史判断替代实验/证据 |
| 第一性原理笔记把随机无限宽 NNGP 先验当成已有训练后猫耳/语义检测器；把核/GP/高维高斯分布混称 | [05](../book/05-neural-networks.md)：区分先验、训练后特征与 NTK；核是协方差/相似结构，不是“高斯分布全集”；有限宽/训练后不自动等于核极限 |
| 单纯词相似扩展成“同一不动点/同一生成元/同一个万物定理” | [10](../book/10-transfer-boundaries.md)：同构只在明确映射下成立；列出六类迁移的条件、待重证结论与不可迁移的金融/经济叙事 |

更细的逐条原稿行号与审稿记录保留在制作过程；本表是实现公开版的“大改单”，不是对未列问题的安全保证。新稿仍可能有笔误或未覆盖的边界，欢迎可核验的纠错。

## 5. 继续读的一手材料（选读入口）

以下仅列常见、可独立检索的主论文/教材入口，帮助回到一手定义与证明；**本次未逐篇打开核页，不声称书中每句已与其对齐，也不以链接数量代替证据**。

- 概率与随机控制：Norris, *Markov Chains*；Levin–Peres–Wilmer, *Markov Chains and Mixing Times*；Fleming–Soner, *Controlled Markov Processes and Viscosity Solutions*；Pham, *Continuous-time Stochastic Control and Optimization with Financial Applications*；Boyd–Vandenberghe, *Convex Optimization*。
- 强化学习：Sutton–Barto, [*Reinforcement Learning: An Introduction*, 2nd ed.](http://incompleteideas.net/book/the-book-2nd.html)；Schulman et al., [Trust Region Policy Optimization](https://arxiv.org/abs/1502.05477)；[High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)；[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)。
- 偏好与后训练：Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)；DeepSeek-AI, [DeepSeekMath](https://arxiv.org/abs/2402.03300)（GRPO 的原始出处之一）。具体实现与后来变体应另查对应论文/代码，不把原始 GRPO 与 DAPO、Dr. GRPO 等混写。
- 生成模型：Ho–Jain–Abbeel, [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)；Song et al., [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456)；Goodfellow et al., [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661)；WGAN 可查 Arjovsky–Chintala–Bottou；离散扩散应查 D3PM 等离散状态路线。
- 核与神经网络：Lee et al., [Deep Neural Networks as Gaussian Processes](https://arxiv.org/abs/1711.00165)；Jacot–Gabriel–Hongler, [Neural Tangent Kernel](https://arxiv.org/abs/1806.07572)；Neal, *Bayesian Learning for Neural Networks*。

原课程的标题（如 Hinton 2012、CS236 2023、CS336）只用于标明笔记来源主题；课程版本、作业与讲义版权归原方，引用前请查其当前官方页面。

## 6. 还缺什么

- 一手引用尚未逐条落到页码/定理号；“来源映射”不是已经完成学术引注的证明。
- 数学证明多为必要推导和反例，不是完整测度论/随机分析/收敛率专著；有限期黏性解、一般无限维滤波、离散扩散的严格框架需要更专业审阅。
- 实验只覆盖三个小模型，未验证真实金融数据、训练大模型、计算预算或统计泛化。未给出投资建议、模型效果或收益保证。
- 原稿一些可继续消化的主题（QP/Markov/DP 的剩余部分、非线性滤波与 POMDP 的更多例子、离散生成模型）是后续工作，不在本版伪装完成。

若你有可追踪的修正或扩展，请按 [贡献指南](../CONTRIBUTING.md) 提交；数学纠错优先给具体式子、条件与反例，代码问题优先给最小可复现。
