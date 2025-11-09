# Agent Learning via Early Experience

基于 Meta 论文 "Agent Learning via Early Experience" 的实现和研究笔记。

## 论文信息

- **标题**: Agent Learning via Early Experience
- **作者**: Kai Zhang, Xiangchao Chen, Bo Liu, et al.
- **机构**: Meta Superintelligence Labs, FAIR at Meta, The Ohio State University
- **arXiv**: [2510.08558](https://arxiv.org/abs/2510.08558)
- **发布日期**: 2025年10月

## 核心思想

论文提出了一种介于监督学习和强化学习之间的"早期经验"（Early Experience）范式，用于训练语言智能体。该方法无需外部奖励信号，而是利用智能体自身的交互经验进行学习。

### 问题背景

现有的智能体训练方法面临挑战：

- **监督微调（SFT）**: 依赖专家演示数据，数据昂贵且多样性有限，模型缺乏对错误后果的理解，泛化能力差
- **强化学习（RL）**: 需要可验证的奖励信号，在真实环境中难以获得，训练不稳定

### 解决方案：Early Experience

"早期经验"让智能体主动尝试非专家动作，并将环境反馈作为学习信号，无需外部奖励。

## 两种核心方法

### 1. 隐式世界建模（Implicit World Modeling, IWM）

**核心思想**: 让智能体学会预测"如果执行某个动作，下一步会发生什么"

**工作原理**:
- 输入：当前状态 + 候选动作
- 输出：预测的下一状态（自然语言形式）
- 训练：使用自然语言预测（NTP）损失

**适用场景**:
- 环境动态稳定、状态转移可预测的任务
- 例如：WebShop（网页结构固定）、ALFWorld（家庭模拟环境规则明确）

### 2. 自我反思（Self-Reflection, SR）

**核心思想**: 让模型学会解释"为什么专家动作比我的尝试更好"

**工作原理**:
- 输入：当前状态 + 专家动作结果 + 次优动作结果
- 输出：自然语言推理，说明专家动作的优势
- 训练：模型同时生成反思和专家动作

**适用场景**:
- 需要多步推理、约束满足或长周期规划的任务
- 例如：TravelPlanner（满足预算、时间约束）、ScienceWorld（按步骤操作实验器材）

## 实验结果

在8个多样化环境中测试，两种方法几乎在所有设置下都优于纯模仿学习：

| 环境 | 类型 | 最佳方法 |
|------|------|----------|
| WebShop | 网页导航 | IWM |
| ALFWorld | 家庭模拟 | IWM |
| TravelPlanner | 旅行规划 | SR |
| ScienceWorld | 科学实验 | SR |
| BFCLv3 | 多轮工具使用 | SR |
| Tau-Bench | 多轮工具使用 | SR |
| SearchQA (F1) | 网页导航 | IWM |
| WebArena-Lite | 网页导航 | IWM |

## 项目结构

```
agent-learning-early-experience/
├── README.md                 # 项目说明
├── requirements.txt          # Python依赖
├── src/                      # 源代码
│   ├── __init__.py
│   ├── iwm.py               # 隐式世界建模实现
│   ├── self_reflection.py   # 自我反思实现
│   ├── environment.py       # 环境接口
│   └── trainer.py           # 训练器
├── examples/                 # 示例代码
│   ├── webshop_example.py   # WebShop环境示例
│   └── travel_planner_example.py  # TravelPlanner示例
├── docs/                     # 文档
│   ├── paper_summary.md     # 论文总结
│   └── implementation_notes.md  # 实现笔记
└── tests/                    # 测试代码
    └── test_iwm.py
```

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行示例

#### 隐式世界建模示例

```bash
python examples/webshop_example.py
```

#### 自我反思示例

```bash
python examples/travel_planner_example.py
```

## 核心代码示例

### 隐式世界建模（IWM）

```python
from src.iwm import ImplicitWorldModel

# 初始化模型
iwm = ImplicitWorldModel(model_name="gpt-4")

# 训练
iwm.train(
    states=current_states,
    actions=candidate_actions,
    next_states=observed_next_states
)

# 预测
predicted_state = iwm.predict(current_state, action)
```

### 自我反思（SR）

```python
from src.self_reflection import SelfReflection

# 初始化模型
sr = SelfReflection(model_name="gpt-4")

# 训练
sr.train(
    states=current_states,
    expert_actions=expert_actions,
    expert_results=expert_results,
    suboptimal_actions=suboptimal_actions,
    suboptimal_results=suboptimal_results
)

# 生成反思和动作
reflection, action = sr.generate(current_state, expert_result, suboptimal_result)
```

## 相关资源

- **论文**: [arXiv:2510.08558](https://arxiv.org/abs/2510.08558)
- **阅读笔记仓库**: [Awesome-Multimodal-Large-Language-Models](https://github.com/yfzhang114/Awesome-Multimodal-Large-Language-Models)
- **知乎文章**: [META：SFT和RL都不是训练agent的最优方案](https://zhuanlan.zhihu.com/p/1969338432376542047)

## 贡献

欢迎提交 Issue 和 Pull Request！

## 许可证

MIT License

## 致谢

本项目基于 Meta 和俄亥俄州立大学的研究论文实现。感谢原作者的开创性工作。
