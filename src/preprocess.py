"""Load raw Excel, rename to short standard aliases, write cleaned CSV.

Data has no missing / duplicates (verified in Phase 0), so the only work here is:
  (1) column renaming
  (2) optional winsorization on extreme outliers
  (3) a one-hot style set of constitution dummies for later use
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import ROOT, ensure_dir, load_config, setup_logger


RENAME_MAP: dict[str, str] = {
    "样本ID": "sample_id",
    "体质标签": "constitution_label",
    "平和质": "s_pinghe",
    "气虚质": "s_qixu",
    "阳虚质": "s_yangxu",
    "阴虚质": "s_yinxu",
    "痰湿质": "s_tanshi",
    "湿热质": "s_shire",
    "血瘀质": "s_xueyu",
    "气郁质": "s_qiyu",
    "特禀质": "s_teping",
    "ADL用厕": "ADL_toilet",
    "ADL吃饭": "ADL_eat",
    "ADL步行": "ADL_walk",
    "ADL穿衣": "ADL_dress",
    "ADL洗澡": "ADL_bathe",
    "ADL总分": "ADL_total",
    "IADL购物": "IADL_shop",
    "IADL做饭": "IADL_cook",
    "IADL理财": "IADL_money",
    "IADL交通": "IADL_transit",
    "IADL服药": "IADL_med",
    "IADL总分": "IADL_total",
    "活动量表总分（ADL总分+IADL总分）": "ACT_total",
    "HDL-C（高密度脂蛋白）": "HDL_C",
    "LDL-C（低密度脂蛋白）": "LDL_C",
    "TG（甘油三酯）": "TG",
    "TC（总胆固醇）": "TC",
    "空腹血糖": "glucose",
    "血尿酸": "uric_acid",
    "BMI": "BMI",
    "高血脂症二分类标签": "y_hyperlipid",
    "血脂异常分型标签（确诊病例）": "y_type",
    "年龄组": "age_group",
    "性别": "gender",
    "吸烟史": "smoking",
    "饮酒史": "drinking",
}

# canonical 8-element short list for 9 constitutions (ordered by label 1..9)
CONSTITUTION_SHORT = [
    "s_pinghe", "s_qixu", "s_yangxu", "s_yinxu",
    "s_tanshi", "s_shire", "s_xueyu", "s_qiyu", "s_teping",
]
LABEL_TO_SHORT = {i + 1: name for i, name in enumerate(CONSTITUTION_SHORT)}

# feature groups for downstream use
BLOOD_FEATURES = ["TC", "TG", "LDL_C", "HDL_C", "glucose", "uric_acid", "BMI"]
ACTIVITY_FEATURES = ["ADL_total", "IADL_total", "ACT_total"]
BASE_COVARIATES = ["age_group", "gender", "smoking", "drinking"]


def load_raw(cfg: dict) -> pd.DataFrame:
    raw = ROOT / cfg["paths"]["raw_data"]
    sheet = cfg["paths"].get("sheet_name")
    if sheet is None:
        sheet = 0
    return pd.read_excel(raw, sheet_name=sheet)


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in RENAME_MAP if c not in df.columns]
    if missing:
        raise KeyError(f"Raw Excel missing expected columns: {missing}")
    return df.rename(columns=RENAME_MAP)


def winsorize(df: pd.DataFrame, cols: list[str], lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            continue
        lo, hi = out[c].quantile([lower, upper])
        out[c] = out[c].clip(lo, hi)
    return out


def add_constitution_dummies(df: pd.DataFrame) -> pd.DataFrame:
    # reference class: 平和质 (label=1), so drop s_pinghe dummy
    for label, name in LABEL_TO_SHORT.items():
        if label == 1:
            continue
        df[f"dummy_{name}"] = (df["constitution_label"] == label).astype(int)
    return df


def build_clean_dataset(cfg: dict, logger) -> pd.DataFrame:
    df = load_raw(cfg)
    df = rename_columns(df)
    logger.info("Loaded + renamed: %d rows, %d cols", *df.shape)
    numeric_cols = BLOOD_FEATURES + ACTIVITY_FEATURES + CONSTITUTION_SHORT
    df = winsorize(df, numeric_cols)
    df = add_constitution_dummies(df)
    return df


def main() -> None:
    cfg = load_config()
    logger = setup_logger("preprocess", Path(cfg["paths"]["logs_dir"]) / "preprocess.log")
    ensure_dir(Path(cfg["paths"]["cleaned_data"]).parent)
    df = build_clean_dataset(cfg, logger)
    out = ROOT / cfg["paths"]["cleaned_data"]
    df.to_csv(out, index=False, encoding="utf-8-sig")
    logger.info("Wrote cleaned data: %s (shape=%s)", out, df.shape)


if __name__ == "__main__":
    main()
