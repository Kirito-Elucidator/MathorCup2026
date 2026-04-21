# MathorCup2026

MathorCup C 题分析代码。

## 用法

当前验证通过的环境版本：`Python 3.11.15`。

先安装依赖：

```bash
pip install -r requirements.txt
```

将原始数据放在 `data/raw/` 下，然后按顺序运行：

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

结果默认输出到 `output/tables/` 和 `output/figures/`。
