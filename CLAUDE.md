# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working in this repository.

## 仓库定位

- 本仓库对应 **2026 MathorCup C 题《中老年人群高血脂症的风险预警及干预方案优化》**。
- 原题 PDF：`docs/2026年第十六届MathorCup数学应用挑战赛题目—C题.pdf`
- 原始数据：`data/raw/附件1：样例数据.xlsx`
- 当前叙事主文档：
  - `problem1.md`：问题 1 已收束写法
  - `problem2.md`：问题 2 已收束写法
  - `result.md`：阶段性结果与修订痕迹
  - `docs/data_dictionary.md`：字段语义
- **不要参考同级目录下的 `26Mathorcup/`**，那是旧 scaffold。

## 当前状态（2026-04-19）

- **问题 1 与问题 2 已基本收束**。后续修改默认以当前源码和 `output/tables/` 为准，不要再把旧口径写回去。
- **问题 3 有稳定代码与结果，但不是本轮主要收束对象**。若写到 Q3，先核对 `src/q3_optimization.py` 和 `output/tables/q3_*`，不要从旧文档反推。
- 如果 `problem1.md`、`problem2.md`、`result.md` 与代码/结果表冲突，**优先相信源码和 `output/tables/`**，然后同步文档。

## 三个问题一句话定位

1. **问题 1**：回答“痰湿严重度如何表征”“高血脂风险由哪些指标预警”“九种体质谁高谁低，以及统计上是否站得住”。
2. **问题 2**：正式答案是**两阶段三级预警模型**，不是完整集 Logistic，也不是 CART。
3. **问题 3**：对痰湿体质患者做 6 个月干预优化，当前代码主线仍是固定 `(k, f)` 枚举模拟。

## 环境与常用命令

- 推荐环境：`conda activate mathorcup2026`
- 安装依赖：`pip install -r requirements.txt`
- 不引入 pytorch / tensorflow / lightgbm 等重型包。

```bash
python -m src.inspect_data
python -m src.preprocess
python -m src.eda
python -m src.q1_screening
python -m src.q2_risk_model
python -m src.q3_optimization
python -m src.problem1_presentation_figures
python -m src.problem2_presentation_figures
```

- **没有** `src.run_all.py`，不要再按旧文档调用。
- 输出主目录：
  - 表：`output/tables/`
  - 展示图：`output/figures/presentation/`
  - 支撑诊断图：`output/figures/supporting/`
  - 日志：`output/logs/`

## 当前代码结构（以仓库现状为准）

```text
MathorCup2026/
├── CLAUDE.md
├── problem1.md
├── problem2.md
├── result.md
├── config/config.yaml
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── output/
│   ├── figures/
│   │   ├── presentation/
│   │   └── supporting/
│   ├── logs/
│   └── tables/
│       └── supporting/
└── src/
    ├── inspect_data.py
    ├── preprocess.py
    ├── eda.py
    ├── q1_screening.py
    ├── q2_risk_model.py
    ├── q3_optimization.py
    ├── problem1_presentation_figures.py
    ├── problem2_presentation_figures.py
    └── utils.py
```

## 基础数据约定

- 数据规模：**1000 样本 × 37 列**，无缺失、无重复。
- `s_tanshi` = 原始列 `痰湿质`，范围 0-65。
- `ACT_total` = `ADL_total + IADL_total`，在样本中机械成立。
- `y_hyperlipid` 阳性率：**79.3%（793/1000）**，严重不平衡。
- `y_type`：`0=阴性, 1=高胆固醇型, 2=高甘油三酯型, 3=混合型`。
- 随机种子：`42`
- 体质 OR 基线：`平和质（label=1）`
- 样本 1/2/3：
  - `ID=1`: `s_tanshi=64`, `age_group=2`, `ACT=38`
  - `ID=2`: `s_tanshi=58`, `age_group=1`, `ACT=40`
  - `ID=3`: `s_tanshi=59`, `age_group=1`, `ACT=63`

## 问题 1：已锁定口径

### 1A 痰湿严重程度

- **正式答案**：表征痰湿严重程度的关键指标就是题目原表中的 `痰湿质` 列本身，也就是当前代码中的 `s_tanshi`。
- **探索性结论**：给定血常规 + 活动量表，基本**无法反推**痰湿积分。
- 当前证据链：
  - 线性三联法基本零命中；
  - 随机森林真 OOB `R² = -0.042`，不能优于均值基线；
  - `q1a_tanshi_profile.csv` 显示痰湿 vs 非痰湿画像差异极弱，BH-FDR 后无显著项。
- **论文可保留的辅助画像指标**：`BMI`、`glucose`、`TC`、`HDL_C`
  - 它们来自 `output/tables/q1a_auxiliary_indicators.csv`
  - 定位只能是“辅助画像”，**不是强预测因子**

### 1B 高血脂风险指标

- **主结论锁定**：`TG`、`TC`、`LDL_C`、`HDL_C`、`uric_acid`
- 其中最核心的主导指标：`TG`、`TC`
- 保护方向指标：`HDL_C`
- 最有价值的代谢辅助预警指标：`uric_acid`
- 当前关键结果（见 `output/tables/q1b_key_features.csv`）：
  - `TG`: `rho=0.489`, `OR=113.44`
  - `TC`: `rho=0.435`, `OR=23.31`
  - `LDL_C`: `OR=1.96`
  - `HDL_C`: `OR=0.451`
  - `uric_acid`: `OR=2.10`
- 需要保留的限定语：
  - `TG` / `TC` 的超大 OR 与高血脂判定式高度相关，属于“定义式附近的弹性”，不要写成独立因果效应。
  - 如果强调“去掉血脂定义项后的提前预警”，主角只剩 `uric_acid`，且能力明显变弱。

### 1C 九种体质贡献差异

- **竞赛口径的排序答案**：阳虚质最高，气郁质最低；痰湿质是后续重点管理对象，但**不是**本数据中最高风险体质。
- 粗发生率排序（见 `output/tables/q1c_crude_rate.csv`）：
  - `阳虚 > 平和 > 特禀 > 湿热 > 气虚 > 阴虚 > 痰湿 > 血瘀 > 气郁`
- **严格统计口径必须同步写明**：
  - 联合 Wald：`χ²=5.993`, `p=0.648`（见 `q1c_joint_wald.json`）
  - 多项 Logistic 经 BH-FDR 后无显著体质-分型关联
- 因此推荐写法是：
  - 可以给出粗率排序；
  - 但不能把“体质对高血脂有显著独立贡献”写死；
  - 痰湿质的“重点”来自赛题后续管理与干预任务，不来自本问中最高发生率或显著 OR。

## 问题 2：已锁定口径

### 正式主模型

- **正式答案固定为两阶段三级预警模型**
- 阶段 1：硬规则识别高风险
  - `n_abn >= 3`
  - 或 `n_abn >= 1 且 s_tanshi >= 60 且 ACT_total < 40`
- 其中
  - `n_abn = I(TC>6.2) + I(TG>1.7) + I(LDL_C>3.1) + I(HDL_C<1.04)`
- 阶段 2：在非高危子集上使用**去掉 TC/TG/LDL_C/HDL_C 的 early-warning Logistic**
  - 阈值 `tau = 0.816`
  - 不再用完整集 Logistic 直接切三级

### 当前正式结果

- 两阶段分层结果（见 `output/tables/q2_two_stage_thresholds.json`）：
  - 低风险：`545`
  - 中风险：`347`
  - 高风险：`108`
- 各层阳性率（见 `q2_two_stage_level_positive_rate.csv`）：
  - 低：`66.8%`
  - 中：`92.5%`
  - 高：`100.0%`
- 阶段 2 性能：
  - in-sample `AUC = 0.676`
  - 5-fold CV `AUC = 0.630 ± 0.020`
  - 5-fold CV `Brier = 0.178 ± 0.004`

### 诊断性支撑线，不是正式答案

- 完整集 Logistic：
  - 5-fold CV `AUC = 0.973 ± 0.011`
  - 作用是证明“把血脂定义项放进特征后，模型几乎在重建判定式”
- 完整 early-warning Logistic（全样本剔除血脂定义项）：
  - 5-fold CV `AUC = 0.595 ± 0.063`
  - 作用是诚实说明“真正的提前预警能力并不强”
- CART：
  - 作用是验证阈值泄漏/规则重参数化
  - **不要**把它作为正式三级预警答案
- 固定阈值规则分类器：
  - 只保留为参照线
  - 不能再作为主模型写进正文

### 核心特征组合：正式写法

- **数据驱动的核心富集组合**来自 `output/tables/q2_high_risk_itemsets.csv`
- 当前最重要的组合是：
  - `TC异常 ∧ TG异常`
  - `TC异常 ∧ TG异常 ∧ 老年(>=60)`
  - `TC异常 ∧ TG异常 ∧ 中活动(40-60)`
  - `LDL异常 ∧ TG异常`
  - `TG异常 ∧ 低活动(ACT<40)`
- 其中 `TC异常 ∧ TG异常` 的 `lift ≈ 1.49`，是首要核心组合。
- **必须区分两件事**：
  - “高风险端真正富集的组合”是上面这些血脂双异常结构；
  - “高痰湿 + 低活动 + 血脂异常”是**阶段 1 的管理升级规则**。
- **不要再写**：
  - “痰湿体质是 Q2 首要数据驱动核心组合”
  - 因为 `痰湿体质` 在该口径下 `lift < 1`，并不富集。

## 问题 3：当前提示

- `src/q3_optimization.py` 仍是固定 `(k, f)` 枚举 + 6 个月模拟。
- 当前代码主线 `FREQ_MAX = 10`，并将 `f<=7` 作为敏感性分析对比，不要把旧的“主模型上限 7”默认写回。
- 若修改 Q3 叙事，先核对：
  - `output/tables/q3_all_patients_plans.csv`
  - `output/tables/q3_full_enumeration.csv`
  - `output/tables/q3_freq_sensitivity.csv`

## 已淘汰或禁止回滚的旧说法

- 不要再写“随机森林可解释痰湿积分 38% 方差”。
  - 那是把训练集 `R²` 误当成 OOB 的旧错误。
- 不要再把 Q1A 写成“可从血常规和活动量表稳定筛出痰湿严重程度指标”。
- 不要再把 Q1C 写成“体质对高血脂有显著独立贡献”。
- 不要再把完整集 Logistic 或 CART 当作 Q2 正式三级预警答案。
- 不要再把“痰湿体质”写成 Q2 Apriori 的首要富集组合。
- 不要省略“完整集高 AUC 来自定义式泄漏”这一解释。

## 写作偏好

- 默认采用**竞赛论文口径**：先给明确答案，再给证据。
- 但**不能**为了成文顺滑而把已经被结果否定的旧结论写回去。
- 对 Q1/Q2，推荐叙事顺序：
  1. 正式答案
  2. 关键数字
  3. 必要限定语
  4. 与旧错误口径的切割
