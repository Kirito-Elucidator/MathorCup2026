"""Phase 0 data inspection: dump columns, dtypes, missing, value ranges, key cross-tabs.

Writes human-readable findings to output/logs/inspect.log and docs/data_dictionary.md.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .utils import ROOT, ensure_dir, load_config, setup_logger


def load_raw(cfg: dict) -> pd.DataFrame:
    raw = ROOT / cfg["paths"]["raw_data"]
    sheet = cfg["paths"].get("sheet_name")
    if sheet is None:
        sheet = 0
    return pd.read_excel(raw, sheet_name=sheet)


def describe_frame(df: pd.DataFrame, logger) -> dict:
    logger.info("Shape: %s", df.shape)
    logger.info("Columns: %s", list(df.columns))
    logger.info("Dtypes:\n%s", df.dtypes.to_string())
    missing = df.isna().sum()
    missing = missing[missing > 0]
    logger.info("Missing (>0):\n%s", missing.to_string() if len(missing) else "  (none)")
    duplicates = df.duplicated().sum()
    logger.info("Duplicated rows: %d", duplicates)
    return {"shape": df.shape, "missing": missing.to_dict(), "dupes": int(duplicates)}


def column_summaries(df: pd.DataFrame, logger) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        kind = "numeric" if pd.api.types.is_numeric_dtype(s) else "categorical"
        summary = {
            "column": col,
            "dtype": str(s.dtype),
            "kind": kind,
            "n_missing": int(s.isna().sum()),
            "n_unique": int(s.nunique(dropna=True)),
        }
        if kind == "numeric":
            summary.update(
                {
                    "min": float(non_null.min()) if len(non_null) else None,
                    "p25": float(non_null.quantile(0.25)) if len(non_null) else None,
                    "median": float(non_null.median()) if len(non_null) else None,
                    "p75": float(non_null.quantile(0.75)) if len(non_null) else None,
                    "max": float(non_null.max()) if len(non_null) else None,
                    "mean": float(non_null.mean()) if len(non_null) else None,
                    "std": float(non_null.std()) if len(non_null) else None,
                }
            )
        else:
            top = non_null.value_counts().head(10)
            summary["top_values"] = top.to_dict()
        rows.append(summary)
    return pd.DataFrame(rows)


def key_crosstabs(df: pd.DataFrame, logger) -> None:
    def find(candidates):
        for c in candidates:
            for col in df.columns:
                if c in str(col):
                    return col
        return None

    const_col = find(["体质标签", "体质类型", "constitution"])
    y_col = find(["高血脂症", "hyperlipidemia"])
    age_col = find(["年龄组", "年龄"])
    gender_col = find(["性别"])

    if const_col:
        vc = df[const_col].value_counts(dropna=False).sort_index()
        logger.info("Constitution distribution (%s):\n%s", const_col, vc.to_string())
    if y_col:
        vc = df[y_col].value_counts(dropna=False)
        logger.info("Hyperlipidemia label distribution (%s):\n%s", y_col, vc.to_string())
    if const_col and y_col:
        ct = pd.crosstab(df[const_col], df[y_col], margins=True)
        logger.info("Constitution × hyperlipidemia:\n%s", ct.to_string())
    if age_col:
        logger.info("Age group distribution:\n%s", df[age_col].value_counts(dropna=False).sort_index().to_string())
    if gender_col:
        logger.info("Gender distribution:\n%s", df[gender_col].value_counts(dropna=False).to_string())


def write_dictionary(summary_df: pd.DataFrame, df: pd.DataFrame, cfg: dict) -> Path:
    # 人工维护 docs/data_dictionary.md；自动 dump 写到另一份，避免覆盖。
    out = ROOT / cfg["paths"]["docs_dir"] / "data_dictionary_auto.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# 数据字典（`附件1：样例数据.xlsx`）")
    lines.append("")
    lines.append(f"- 样本数：{df.shape[0]}；字段数：{df.shape[1]}")
    lines.append("- 由 `src/inspect_data.py` 自动生成。后续如发现列名/语义需要映射，请在 `config/config.yaml` 补充并重写此文件。")
    lines.append("")
    lines.append("## 字段一览")
    lines.append("")
    lines.append("| 列名 | 类型 | 缺失 | 唯一值 | 摘要 |")
    lines.append("| --- | --- | ---: | ---: | --- |")
    for _, row in summary_df.iterrows():
        if row["kind"] == "numeric":
            snippet = f"min={row['min']:.3g}, median={row['median']:.3g}, max={row['max']:.3g}"
        else:
            top = row.get("top_values") or {}
            snippet = "; ".join(f"{k}:{v}" for k, v in list(top.items())[:5])
        lines.append(f"| `{row['column']}` | {row['kind']} ({row['dtype']}) | {row['n_missing']} | {row['n_unique']} | {snippet} |")
    lines.append("")
    lines.append("## 待确认的语义映射")
    lines.append("")
    lines.append("- 体质标签列（预期取值 1-9）对应 `config.constitution.labels`。")
    lines.append("- 体质积分列（0-100）：核实是每人一个综合积分，还是 9 列分别的积分。")
    lines.append("- **痰湿积分**：数据中若存在独立列则直接使用；若只有“体质积分”，需与 `constitution==5` 时语义对齐（写明决策）。")
    lines.append("- ADL、IADL、活动量表总分三列：需核验是否满足 总分 ≈ ADL + IADL。")
    lines.append("- 高血脂症二分类标签（0/1）与血脂异常分型（1/2/3，仅确诊病例）可能为同一列或两列。")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    cfg = load_config()
    ensure_dir(cfg["paths"]["logs_dir"])
    ensure_dir(cfg["paths"]["tables_dir"])
    ensure_dir(cfg["paths"]["docs_dir"])
    logger = setup_logger("inspect", Path(cfg["paths"]["logs_dir"]) / "inspect.log")

    df = load_raw(cfg)
    describe_frame(df, logger)
    summary_df = column_summaries(df, logger)
    summary_path = ROOT / cfg["paths"]["tables_dir"] / "phase0_column_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    logger.info("Wrote column summary: %s", summary_path)
    key_crosstabs(df, logger)
    dic_path = write_dictionary(summary_df, df, cfg)
    logger.info("Wrote data dictionary: %s", dic_path)


if __name__ == "__main__":
    main()
