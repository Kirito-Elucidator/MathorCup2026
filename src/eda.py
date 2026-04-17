"""Phase 1 EDA: descriptive stats, distribution plots, correlation heatmap."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .preprocess import (
    ACTIVITY_FEATURES,
    BASE_COVARIATES,
    BLOOD_FEATURES,
    CONSTITUTION_SHORT,
    build_clean_dataset,
)
from .utils import ROOT, ensure_dir, load_config, setup_logger, setup_matplotlib_zh


CONSTITUTION_CN = {
    "s_pinghe": "平和质", "s_qixu": "气虚质", "s_yangxu": "阳虚质",
    "s_yinxu": "阴虚质", "s_tanshi": "痰湿质", "s_shire": "湿热质",
    "s_xueyu": "血瘀质", "s_qiyu": "气郁质", "s_teping": "特禀质",
}


def descriptive_stats(df: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    num_cols = BLOOD_FEATURES + ACTIVITY_FEATURES + CONSTITUTION_SHORT
    desc = df[num_cols].describe(percentiles=[0.25, 0.5, 0.75]).T
    desc["missing"] = df[num_cols].isna().sum().values
    desc.to_csv(tables_dir / "eda_descriptive.csv", encoding="utf-8-sig")
    return desc


def distribution_plots(df: pd.DataFrame, fig_dir: Path) -> None:
    num_cols = BLOOD_FEATURES + ["s_tanshi", "ACT_total"]
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        ax = axes[i]
        ax.hist(df[col].values, bins=30, color="#4c78a8", alpha=0.85)
        ax.set_title(col)
    for j in range(len(num_cols), len(axes)):
        axes[j].axis("off")
    fig.suptitle("数值变量分布", fontsize=14)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_distributions.png", dpi=150)
    plt.close(fig)


def constitution_vs_hyperlipid(df: pd.DataFrame, tables_dir: Path, fig_dir: Path) -> pd.DataFrame:
    grp = df.groupby("constitution_label")["y_hyperlipid"].agg(["count", "sum", "mean"]).reset_index()
    grp.columns = ["constitution_label", "n", "n_pos", "rate"]
    label_to_cn = {1: "平和质", 2: "气虚质", 3: "阳虚质", 4: "阴虚质",
                   5: "痰湿质", 6: "湿热质", 7: "血瘀质", 8: "气郁质", 9: "特禀质"}
    grp["constitution"] = grp["constitution_label"].map(label_to_cn)
    grp = grp.sort_values("rate", ascending=False)
    grp.to_csv(tables_dir / "eda_constitution_rate.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(grp["constitution"], grp["rate"], color="#e45756", alpha=0.9)
    ax.set_ylabel("高血脂粗发生率")
    ax.set_title("9 种体质 vs 高血脂粗发生率")
    for i, (r, n) in enumerate(zip(grp["rate"], grp["n"])):
        ax.text(i, r + 0.01, f"{r:.2%}\n(n={n})", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_constitution_rate.png", dpi=150)
    plt.close(fig)
    return grp


def correlation_heatmap(df: pd.DataFrame, fig_dir: Path) -> pd.DataFrame:
    cols = BLOOD_FEATURES + ACTIVITY_FEATURES + ["s_tanshi", "y_hyperlipid"]
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, square=True)
    ax.set_title("Spearman 相关性热图（血常规+活动+痰湿积分+高血脂）")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_corr_heatmap.png", dpi=150)
    plt.close(fig)
    return corr


def main() -> None:
    cfg = load_config()
    setup_matplotlib_zh(cfg.get("fonts", []))
    logger = setup_logger("eda", Path(cfg["paths"]["logs_dir"]) / "eda.log")
    tables_dir = ensure_dir(cfg["paths"]["tables_dir"])
    fig_dir = ensure_dir(cfg["paths"]["figures_dir"])

    df = build_clean_dataset(cfg, logger)
    desc = descriptive_stats(df, tables_dir)
    logger.info("Descriptive written (%d rows).", len(desc))
    distribution_plots(df, fig_dir)
    grp = constitution_vs_hyperlipid(df, tables_dir, fig_dir)
    logger.info("Constitution crude-rate:\n%s", grp.to_string(index=False))
    corr = correlation_heatmap(df, fig_dir)
    corr.to_csv(tables_dir / "eda_spearman_matrix.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
