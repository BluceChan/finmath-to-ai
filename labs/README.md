# 配套数值实验

这三个脚本把正文中的核对点缩小到能逐项手算的模型。它们是**实现与公式的数值一致性检查**，不是实证结论、交易策略或对训练算法的完备模拟。

| 脚本 | 对应正文 | 检查什么 | 不证明什么 |
|---|---|---|---|
| [01_markov_mixing.py](01_markov_mixing.py) | [01 章](../book/01-ergodicity.md) | $P\pi=\pi$；不可约非周期链的分布收敛；周期链分布振荡但 Cesàro/访问频率平均；固定种子采样的频率 | 不证明一般时变/部分观测过程的遍历性；样本频率不等于精确分布 |
| [02_bellman_operators.py](02_bellman_operators.py) | [07 章](../book/07-reinforcement-learning.md) 的回报/算子；[03 章](../book/03-control-hjb.md) 的有限期与迭代区别 | Bellman 最优算子的折扣压缩、残差、有限期倒推和无限期值迭代共享算子但问题不同 | 单次 backup 不是完整策略评估；压缩结论依赖题设；不代表 HJB 或 PPO 收敛 |
| [03_kl_bandit.py](03_kl_bandit.py) | [09 章](../book/09-posttraining.md) 的 KL 正则闭式；07 章的策略梯度 | softmax 闭式与镜像上升的数值一致；隐式分数 $\beta\log(\pi^\ast/q)$ 仅在常数的意义下还原奖励 | 六臂 bandit 不是序列决策 MDP；这里的代数不是一般 DPO 的推导；有限步数值接近不是定理 |

## 环境与运行

在仓库根目录（含 README.md 的目录），本地已在 Python 3.12.10 / NumPy 2.5.3 上验证。依赖声明见 [requirements.txt](../requirements.txt)，只要求 NumPy >= 1.26。建议使用隔离环境：

    python -m venv .venv
    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python labs/01_markov_mixing.py
    python labs/02_bellman_operators.py
    python labs/03_kl_bandit.py

Windows 可用 .venv\Scripts\python.exe；macOS/Linux 可用 .venv/bin/python。CI 在 Ubuntu、Python 3.12 安装 requirements.txt 后按同样顺序运行；GitHub Actions 的首次结果以托管仓库实际运行记录为准。

## 实验读法

**01：先看转移矩阵的行约定。** $P_{ij}=\Pr(X_{k+1}=j\mid X_k=i)$，所以分布行向量 $\mu$ 一步更新为 $\mu P$。例中

$$
P=\begin{pmatrix}0.7&0.3\cr0.4&0.6\end{pmatrix}
$$

精确平稳分布 $(4/7,3/7)$，次特征值 $0.3$，误差 $\frac67(0.3)^k$。另一个换位链

$$
P=\begin{pmatrix}0&1\cr1&0\end{pmatrix}
$$

的唯一平稳分布是 $(1/2,1/2)$，但从确定初态出发每一步在 0/1 间振荡；两种链的差别正是“不变分布存在”与“分布收敛”的差别。固定种子 20261226 采样 100000 次，只是统计核对，不应拿来替代解析计算。

**02：把奖励表先当模型输入。** 状态 2 个、动作 3 个，折扣 0.9； $R(s,a)$ 与转移核都是精确定义的题设，脚本没有声称从数据中识别了奖励函数。最优备份 $TV=\max_a\lbrace{}R(s,a)+\gamma\sum_{s'}P(s,a,s')V(s')\rbrace$ 的无穷范数 Lipschitz 常数是 0.9，固定点残差为 8.24e-14（有限精度）。269 次是此容差下的迭代轮数，不是理论混合/收敛时间。有限期递推从 $V_0=0$ 按同一个备份复合 $h$ 次，结果随期限 h 增多趋近无限期解；它不是一个“无限期对局中的前 h 步最优计划”。终端值若不同，就从新的终端条件倒推。

**03：闭式优于数值接近。** 优化 $\pi\cdot r-\beta\thinspace{}\mathrm{KL}(\pi\Vert q)$ 得 $\pi_i^\ast\propto q_i\exp(r_i/\beta)$，最优值为 $\beta\log\sum_iq_i\exp(r_i/\beta)$。从最优解反解出的 $\hat r_i=\beta\log(\pi_i^\ast/q_i)$ 与 r 只差常数；这不意味着从任意偏好数据都能无代价恢复真实奖励，也不意味着一般 MDP 的最优策略都是 Gibbs。镜像上升用闭式目标梯度作检查，步长与终止容差在脚本中显式给出；固定种子重复运行应当一致。 $\beta=0.2$ 时梯度上升与闭式的最大差约为 $2.3\times10^{-5}$，其他列在小容差下更接近；不要把浮点等式/极小差当成解析证明。

## 测试覆盖

[tests/test_labs.py](../tests/test_labs.py) 用标准库 unittest，共 10 个测试：平稳解与分布收敛、周期链不遗忘的反例；Bellman 压缩、固定点残差、有限期递推；KL 闭式的一阶条件、镜像上升接近闭式、隐式 reward 的常数差、非法参数拒绝。测试文件动态载入以数字开头的脚本；新增实验时应同时增加测试并在 CI 注册，不以退出码 0 替代断言。

发现数值或公式不一致，请按 [贡献指南](../CONTRIBUTING.md) 附上：期望值、实得值、命令、Python/NumPy 版本、种子、公式推导与对应章节。科学结论若超出本玩具模型假设，应另写推导/实验，不直接改这里去“支持结论”。
