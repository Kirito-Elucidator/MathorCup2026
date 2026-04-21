# MathorCup2026

MathorCup C 题建模代码与论文整理仓库。

## 目录约定

- `src/`：分析与出图源码
- `data/raw/`：原始数据
- `data/processed/`：清洗后的中间数据
- `output/tables/`：正式结果表
- `output/tables/supporting/`：支撑诊断表、敏感性分析、对照输出
- `output/figures/`：分析图主目录
- `output/figures/presentation/`：正文展示图
- `output/figures/supporting/`：支撑诊断图
- `docs/`：题目、数据字典与参考材料
- `appendices/`：论文附录代码摘录

## 常用入口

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

## 输出约定

- Markdown 正文图默认引用 `output/figures/presentation/`
- 论文支撑诊断图默认引用 `output/figures/supporting/`
- `problem2.tex` 已改为直接读取 `output/figures/...`，不再依赖根目录重复的 `figures/`
- 若新增脚本输出，请优先判断其属于“正式交付”还是“支撑诊断”，不要混写到同一目录
