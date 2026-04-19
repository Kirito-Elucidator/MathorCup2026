# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 赛题背景（保持方向不跑偏，务必先读）

- 这是 **2026 MathorCup C 题《中老年人群高血脂症的风险预警及干预方案优化》** 的参赛代码仓库。
- 原题 PDF：`../MathorCup2026/2026年第十六届MathorCup数学应用挑战赛题目—C题.pdf`
- 分阶段方案主文件：`~/.claude/plans/mathorcup-c-repo-phase-serialized-dusk.md` — **修改前必读**，实施计划（Phase 0~4）在此。
- 数据：1000 例中老年患者，字段见 `docs/data_dictionary.md`（由 Phase 0 产出）。
- **不要参考同级目录下的 `26Mathorcup/`** —— 那是旧版本的 scaffold，本项目独立实现。

## 三个问题一句话定位

1. **问题 1**：从血常规 + 活动量表中筛选"表征痰湿严重程度"和"预警高血脂风险"的关键指标；给出 9 种体质对发病风险的 OR/贡献度。
2. **问题 2**：构建低/中/高三级风险预警模型，说明阈值依据，识别"痰湿体质 + 低活动 + 高血脂指标"类的核心特征组合。
3. **问题 3**：针对痰湿体质患者（体质标签=5），在年龄/活动/成本约束下，优化 6 个月干预方案（调理级别 × 活动强度 × 频次），并给出样本 ID=1,2,3 的最优方案。

## 开发环境

- **conda 环境名固定为 `mathorcup2026`**（Python 3.11）。所有脚本都假设已 activate 此环境。
  ```bash
  conda activate mathorcup2026
  pip install -r requirements.txt
  ```
- 依赖：pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib, seaborn, openpyxl, pyyaml, mlxtend
- **不要**安装 pytorch / tensorflow / lightgbm 等重型包——题目规模（n=1000）不需要。

## 常用命令

```bash
# 单步运行各阶段（开发时调试用）
python -m src.inspect_data         # Phase 0 数据勘察
python -m src.preprocess           # 清洗并写入 data/processed/
python -m src.eda                  # 描述统计与 EDA 图
python -m src.q1_screening         # 问题 1 筛选 + 体质 OR
python -m src.q2_risk_model        # 问题 2 三级风险模型
python -m src.q3_optimization      # 问题 3 干预优化

# 一键跑完（交付/重现）
python -m src.run_all
```

所有输出落在 `output/tables/`、`output/figures/`、`output/logs/`。

## 代码架构（big picture）

```
26Mathorcup-v2/
├── data/raw/附件1：样例数据.xlsx       <- 原始附件（只读）
├── data/processed/                     <- 清洗后/建模用 CSV
├── config/config.yaml                  <- 路径、阈值、随机种子、列名映射
├── src/
│   ├── utils.py                        <- 日志、中文字体、保存器
│   ├── inspect_data.py                 <- Phase 0：探查列名/分布/缺失
│   ├── preprocess.py                   <- 清洗（缺失、异常、编码）
│   ├── eda.py                          <- 描述统计 + 图
│   ├── q1_screening.py                 <- 问题 1：相关 + LASSO + OLS + 体质 OR
│   ├── q2_risk_model.py                <- 问题 2：Logistic 概率分层 + CART 规则
│   ├── q3_optimization.py              <- 问题 3：枚举 (k,f) 组合 + 24 周模拟
│   └── run_all.py                      <- 编排 Phase 1→3
├── output/{tables,figures,logs}/
├── docs/
│   ├── data_dictionary.md              <- 列语义对照
│   └── method_summary.md               <- 方法章节可粘贴到论文
└── CLAUDE.md                           <- 你正在读的这份
```

**数据流**：`raw xlsx → preprocess → processed csv →{ q1_screening, q2_risk_model, q3_optimization } → output/`

## 竞赛交付口径（非常重要）

- 这是**3 天速成数模比赛**，默认目标不是写学术审稿级论文，而是要在有限时间内产出**完整、明确、可自圆其说**的答案。优先级为：
  1. **先给出可交付的明确结论**
  2. **再保证逻辑自洽、图表可支撑**
  3. **最后才是统计口径上的最严格保守表达**
- 后续分析与写作中，**不要默认采用过于严苛的否定式口径**。当严格显著性不足、但方向、排序、效应量、模型点估计或领域解释基本一致时：
  - 不要只写“无显著差异”“无法判断”“不能下结论”；
  - 应优先整理成**主指标 + 辅助指标**、**高低风险排序**、**核心特征 + 次要特征**、**主结论 + 敏感性补充**这类竞赛论文更实用的表达。
- 对 Q1/Q2/Q3 这类题，默认要求是**给出明确答案**，而不是只做分析过程汇报。能排序就排序，能分层就分层，能给阈值就给阈值，能给样本方案就给具体方案。
- 允许采用**综合判定口径**来形成最终结论，而不是只靠单一 p 值裁决。综合判定可包括：
  - 相关系数、OR、效应量、重要性排序、模型方向是否一致；
  - 可视化是否清楚支持正文叙事；
  - 是否符合题目设定与业务/中医/临床常识；
  - 是否有利于形成完整的论文叙事链条。
- 图表服务于论文表达，不要求把所有分析图都放进正文。允许专门制作**论文展示版图**：
  - 可以重排顺序、换更合适的坐标尺度、重写标题、突出重点变量；
  - 可以只保留 5–6 张最能支撑结论的图；
  - 原始分析图可留在 `output/figures/`，但正文不必全部使用。
- 写作时默认采用**竞赛论文口径**：
  - 先写结论，再写证据；
  - 少写冗长保守前提，多写“本研究认为”“综合结果表明”“据此可将……视为……”；
  - 允许把弱信号整理成“辅助指标”“辅助画像”“重点管理对象”，而不是一律判为“无效”。
- 简言之：**后续做题默认追求“结果明确、论据够用、逻辑自洽、便于成文”**，而不是把自己卡死在过度保守的学术表达里。

## 建模约定（已由 Phase 0 数据勘察锁定）

- **数据概况**：1000 样本 × 37 列，**无缺失、无重复**。`docs/data_dictionary.md` 列出了全部字段与代码别名。
- **痰湿积分 `s_tanshi`** = 原始列 `痰湿质`（0-65）。其余 8 个体质列同理是该体质积分（0-55）。
- **活动总分 `ACT_total`** = 原始列 `活动量表总分（ADL总分+IADL总分）`，实测 1000/1000 等于 ADL+IADL。
- **高血脂二分类严重不平衡**：正例 79.3%（793/1000），负例 20.7%。Logistic 报 AUC+Brier，必要时 `class_weight='balanced'`；不做 SMOTE。
- **血脂异常分型** (`y_type`) 已把 0 留给阴性，1=高胆固醇、2=高甘油三酯、3=混合型。
- **随机种子**：`config.analysis.random_seed = 42`，所有 sklearn/numpy 都用它。
- **体质参考类**：Logistic 回归以"平和质（=1）"为基线算 OR。
- **样本 1/2/3 属性**（问题 3 必答）：
  - ID=1: 痰湿积分 64, 年龄组 2, ACT 38 → 合法 k∈{1}（活动约束）
  - ID=2: 痰湿积分 58, 年龄组 1, ACT 40 → 合法 k∈{1,2}
  - ID=3: 痰湿积分 59, 年龄组 1, ACT 63 → 合法 k∈{1,2,3}

## 问题 3 关键数学（最容易写错的地方）

- 决策变量：活动强度 `k∈{1,2,3}`、周频次 `f∈{1..10}`；调理等级 `ℓ_m` 由**当月初**痰湿积分**自动映射**（<59→1，59–61→2，≥62→3），**不是独立变量**。
- 月下降率：`d(k,f) = 0 if f<5 else 0.03·(k−1) + 0.01·(f−5)`。
- 演化：`s_{m+1} = s_m · (1 − d)`；24 周 = 6 个月；每月 4 周。
- 月成本：`C_m = TCM_cost[ℓ_m] + 4·f·ACT_cost[k]`，其中 `TCM_cost=[30,80,130]`，`ACT_cost=[3,5,8]`。
- 总成本硬约束：`Σ C_m ≤ 2000`。
- 约束：年龄（40-59可1/2/3；60-79可1/2；80-89仅1）× 活动总分（<40仅1；40-60可1/2；≥60可1/2/3）取交集。
- 求解：**枚举全部合法 (k,f)**（每人 ≤ 30 种），24 周模拟，取使 `s^TS_{6}` 最小且成本 ≤ 2000 的方案；并列取成本更低者。

## 产出交付清单（Phase 4 结束时应全部存在）

- `output/tables/all_results.xlsx`（合并全部表）
- `output/tables/q1_final_key_features.csv`
- `output/tables/q1_constitution_or.csv`
- `output/tables/q2_risk_level_predictions.csv` + `q2_risk_thresholds.json`
- `output/tables/q3_all_patients_plans.csv`
- `output/tables/q3_feature_to_plan_mapping.csv`
- `output/tables/q3_sample_1_2_3.md`（论文正文用）
- `output/figures/`：相关性热图、LASSO 路径、OR 森林、ROC、决策树、方案分布
- `docs/method_summary.md`：每个问题的数学公式 + 选型理由（可粘贴到论文）

## 禁止事项（踩过的坑 / 作者偏好）

- 不要复用 `../26Mathorcup/` 下的旧代码。
- 不要引入深度学习。
- 不要为了"花哨"换更复杂算法——稳定 > 炫技。
- 不要跳过 Phase 0 的数据勘察就进 Phase 1，列语义模糊会把后面全带偏。
- 不要先做 Phase 3b（动态月切换），先把 Phase 3a（整期固定策略）跑稳。
