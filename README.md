# 从金融数学到 AI：结构、条件与边界

> 面向有金融数学、概率、随机过程或最优化训练，希望系统进入人工智能的读者。
>
> 迁移的是结构，不是结论。

这本书从一个金融数学硕士、长期从事金融研究的人的真实学习笔记出发，重写了关于 Markov 链、随机控制、滤波、神经网络、生成模型、强化学习与大模型后训练的 30 篇记录。它不把“HJB、Bellman、扩散、PPO、GRPO”排成同一种口号，而逐章追问：**研究对象是什么？在哪个空间？用了什么范数或正则条件？结论换一个信息集或数据分布还成立吗？** 对金融从业者，这意味着知道何时能借用生成模型、如何避免前视偏差与回测幻觉；对 AI 研究者，这是一条从金融数学严格性出发、到达当代训练目标与近似损失的路径。

## 这本项目解决什么问题

学习 AI 时，金融量化背景既是资产也是负担：熟悉条件期望、SDE 与动态规划，容易把形式相似误认成结论相同。已有 WorkBuddy 版初稿把材料扩成多卷、保留了不少未经核验的强断言，也未把先修依赖与可跳读的专题分开说明。本次重写保留项目名 finmath-to-ai，但不沿用那一版的章节骨架与稿件：书稿按先修依赖重组，区分“证明”“经验性近似”“仅作类比”，对有争议的原笔记明确降级或纠正。旧稿另存于工作区备份，不随本仓库发布。

这不是另一份“AI 统治金融”的预测、提示词合集或投资建议；也尚未替代任何一门需要逐证定理、逐个复现实验的研究生课程。它的目标是一个**可审计、可纠错、可继续协作的开源书稿第一版**。

## 章节目录

| 模块 | 章节 | 核心问题 |
|---|---|---|
| 概率与优化 | [01 遍历性](book/01-ergodicity.md) | 分布何时遗忘初值？时间平均何时等于空间平均？区分不可约、非周期、正常返与谱隙 |
| 概率与优化 | [02 平稳性与最优性](book/02-stationarity-and-optimality.md) | 严/弱平稳、Markov 不变分布与 KKT 驻点不是同一对象；QP 与二阶条件 |
| 连续时间与信息 | [03 随机控制与 HJB](book/03-control-hjb.md) | 控制进入漂移；日历/剩余时间、生成元/HJB、黏性解、验证定理与金融用法边界 |
| 连续时间与信息 | [04 信念与滤波](book/04-belief-and-filtering.md) | 部分观测何时化为信念状态？Kalman/Wonham 与一般无限维滤波的区别；对偶控制 |
| 表示与生成 | [05 神经网络与第一性原理](book/05-neural-networks.md) | 反向传播、softmax/交叉熵、优化与泛化；宽网络的 NNGP/NTK 极限 |
| 表示与生成 | [06 生成模型](book/06-generative-models.md) | ELBO、score、flow/GAN、能量模型与扩散 SDE；评估指标各自测什么 |
| 决策与后训练 | [07 强化学习基础](book/07-reinforcement-learning.md) | MDP、回报、Bellman、TD/GAE；近似 critic、折扣、终止与随机逼近的条件 |
| 决策与后训练 | [08 策略梯度与 PPO](book/08-policy-gradient-ppo.md) | 概率比、优势、clip 与信赖域的差别；首步、数据复用、梯度反例 |
| 决策与后训练 | [09 后训练](book/09-posttraining.md) | RLHF 的 KL 目标、Gibbs 闭式、DPO、GRPO 与 RLVR 的适用边界 |
| 迁移与贡献 | [10 迁移的边界](book/10-transfer-boundaries.md) | 六类可迁移结构；金融研究的泄漏/成本/样本外清单；如何提出第一份贡献 |
| 数学先修 | [附录 D　数学先修卡](book/appendix/D-math-notes.md) | 随机游走、二次变差、生成元、半群、离散化；补原笔记的短推导 |

**推荐起点**：金融从业者先读 01→02→07→08→09→10；偏生成模型读 05→06；偏数学读附录 D→01→02→03→04。完整读路、章节依赖、时间/记号约定见 [阅读地图](book/README.md)，原稿逐篇取舍与思考题索引见 [来源说明](sources/README.md)。

## 立即验证

已在 Python 3.12.10 / NumPy 2.5.3 本地运行：**10 个数值单元测试通过**，三个实验脚本退出码均为 0。建议在隔离环境中执行：

    python -m venv .venv
    python -m pip install -r requirements.txt
    python scripts/check_repository.py
    python -m unittest discover -s tests -v
    python labs/01_markov_mixing.py
    python labs/02_bellman_operators.py
    python labs/03_kl_bandit.py

- [三个实验的说明](labs/README.md)：输入、检查量、预期输出与“它们不证明什么”。
- [离线仓库校验器](scripts/check_repository.py)：标准库检查必填文件、标题、相对链接、章节编号、忽略规则与 CI 关键命令。
- [CI 工作流](.github/workflows/ci.yml)：Ubuntu + Python 3.12，安装依赖后检查结构、编译、跑单元测试并对三个脚本逐一做冒烟测试。托管平台首次运行尚待推送后确认。
- 本地草稿不包含已训练的 AI 模型，也不包含或声称获得任何金融数据授权；所有实验都是可手算的小模型。

## 仓库结构

    finmath-to-ai/
    ├── README.md                     项目入口（本文件）
    ├── book/                         10 章正文、阅读地图、附录 D
    ├── labs/                         三个 NumPy 实验与说明
    ├── tests/                        标准库 unittest，共 10 项
    ├── sources/README.md             30 篇原笔记的落位、修订与显式思考题索引
    ├── scripts/check_repository.py   离线编辑/链接校验
    ├── .github/workflows/ci.yml      GitHub Actions
    ├── docs/PUBLISHING.md            本地校验、身份与推送/回滚步骤
    ├── CONTRIBUTING.md               贡献范围、PR 与审稿标准
    ├── LICENSE                       正文/代码分许可证的总说明
    ├── licenses/                     CC BY-SA 4.0 归属说明与 MIT 全文
    ├── requirements.txt              运行实验所需 NumPy
    └── .gitignore

根目录的原始个人笔记不复制进仓库：它们含大量未核验转述、内部提问和编辑标记，不适合直接充当公开成稿。发布的是经过逐章重写、限定与可执行核对的内容；[来源说明](sources/README.md) 记录了原稿到新章的追踪关系，不把阅读笔记的原有权威当作证明。

## 编辑与学术标准

1. **对象先于结论**：区分概率与函数、线性生成元与非线性 HJB、有限期倒推与无限期不动点、预测目标与决策目标。凡写“因此/等价/总是”，应能指出前件。
2. **条件与反例并列**：接受周期链的唯一不变分布不保证分布收敛、非凸 KKT 不是全局证书、clip 不是 KL 球、生成模型不是定价模型等反例。删改旧稿不是掩盖问题，可追踪的修订见来源说明。
3. **来源分级**：把数学推导、数值检查、二手课程/播客转述和个人猜想分开。原始课程标题只作学习主题索引；本稿不把二手内容包装为讲者逐字原话。前沿模型名称与时效性判断不进入稳定结论。
4. **可复现但不过度外推**：脚本使用显式模型、固定种子、断言与容差；数值一致不证明一般收敛、经济因果或交易盈利。金融应用必须另行检查数据时点、成本、样本外与风险。
5. **AI 使用透明**：本项目可用 AI 进行整理、审稿与复现辅助；贡献者须对提交内容负责，禁止未核验转录、受限材料与伪造引用。详见 [贡献指南](CONTRIBUTING.md)。

## 协作与许可

欢迎三类贡献：可核验的数学纠错/反例，最小可复现的代码或数据检查，以及有真实时点与边界的金融应用。请先读 [CONTRIBUTING.md](CONTRIBUTING.md)；提 issue/PR 时写清对象、假设、公式、来源或复现命令。

- **原创正文、README、docs、sources**： [CC BY-SA 4.0](licenses/CC-BY-SA-4.0.md)（Creative Commons Attribution-ShareAlike 4.0；官方文本链接在该说明内）。
- **labs、tests、scripts、CI 配置**： [MIT](licenses/MIT.txt)。
- 总说明见 [LICENSE](LICENSE)。第三方课程、论文、品牌与他人贡献的素材不因本项目而被重新许可；引用范围与权利仍归原权利人，转载前请核对。

**版本状态**：v0.1 本地审阅候选，日期 2026-12-26。尚未登录用户 GitHub、未建远端、未推送；提交身份、远端仓库名与首次 CI 待维护者确认。发布步骤和数据安全提示见 [docs/PUBLISHING.md](docs/PUBLISHING.md)。在公开仓库出现前，本文件不是已发布教材或经同行评议成果的声明。
