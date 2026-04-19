"""Presentation-focused figures for problem1.md.

These figures do not change any underlying analysis. They only repackage
existing Q1 outputs into more focused visuals for the report narrative.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import ROOT, ensure_dir, load_config, setup_matplotlib_zh


TABLES_DIR = ROOT / "output" / "tables"
FIG_DIR = ROOT / "output" / "figures"


def _load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / name)


def plot_q1a_auxiliary_focus() -> Path:
    df = _load_csv("q1a_auxiliary_indicators.csv")
    keep = ["BMI", "glucose", "TC", "HDL_C"]
    plot_df = df[df["feature"].isin(keep)].copy()
    order = ["BMI", "glucose", "TC", "HDL_C"]
    plot_df["feature"] = pd.Categorical(plot_df["feature"], categories=order, ordered=True)
    plot_df = plot_df.sort_values("feature")

    labels = {
        "BMI": "BMI",
        "glucose": "空腹血糖",
        "TC": "总胆固醇 TC",
        "HDL_C": "高密度脂蛋白 HDL-C",
    }
    values = plot_df["permutation_importance_mean"].to_numpy()
    y = np.arange(len(plot_df))
    colors = ["#d95f02", "#4c78a8", "#72b7b2", "#54a24b"]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bars = ax.barh(y, values, color=colors, edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels([labels[f] for f in plot_df["feature"]])
    ax.invert_yaxis()
    ax.set_xlabel("相对重要性（permutation importance）")
    ax.set_title("1A 痰湿严重程度的辅助画像指标", pad=22)
    ax.text(
        0,
        1.06,
        "核心指标仍为痰湿质；下图仅展示用于辅助画像的 4 个代表性指标",
        transform=ax.transAxes,
        fontsize=10,
        color="#555555",
    )
    ax.set_xlim(0, max(values) * 1.22)
    for bar, val in zip(bars, values):
        ax.text(val + 0.004, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=10)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "problem1_q1a_auxiliary_focus.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_q1a_full_rank() -> Path:
    df = _load_csv("q1a_auxiliary_indicators.csv").copy()
    order = ["BMI", "glucose", "TC", "HDL_C", "uric_acid", "TG", "LDL_C", "ACT_total"]
    df["feature"] = pd.Categorical(df["feature"], categories=order, ordered=True)
    plot_df = df.sort_values("feature").copy()
    label_map = {
        "BMI": "BMI",
        "glucose": "空腹血糖",
        "TC": "总胆固醇 TC",
        "HDL_C": "高密度脂蛋白 HDL-C",
        "uric_acid": "血尿酸",
        "TG": "甘油三酯 TG",
        "LDL_C": "低密度脂蛋白 LDL-C",
        "ACT_total": "活动总分",
    }
    highlight = {"BMI", "glucose", "TC", "HDL_C"}
    colors = ["#4c78a8" if f in highlight else "#c7c7c7" for f in plot_df["feature"]]

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    y = np.arange(len(plot_df))
    values = plot_df["permutation_importance_mean"].to_numpy()
    bars = ax.barh(y, values, color=colors, edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels([label_map[f] for f in plot_df["feature"]])
    ax.invert_yaxis()
    ax.set_xlabel("相对重要性（permutation importance）")
    ax.set_title("1A 血常规与状态指标的辅助解释力排序", pad=22)
    ax.text(
        0,
        1.06,
        "蓝色为正文保留的辅助指标，灰色为未进入最终表述的候选指标",
        transform=ax.transAxes,
        fontsize=10,
        color="#555555",
    )
    ax.set_xlim(0, max(values) * 1.18)
    for bar, val in zip(bars, values):
        ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "problem1_q1a_full_rank.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_q1b_key_or_log() -> Path:
    df = _load_csv("q1b_key_features.csv")
    plot_df = df[df["selected_majority"]].copy()
    plot_df = plot_df.sort_values("OR", ascending=True)

    label_map = {
        "TG": "TG",
        "TC": "TC",
        "LDL_C": "LDL-C",
        "HDL_C": "HDL-C",
        "uric_acid": "血尿酸",
    }

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for i, row in enumerate(plot_df.itertuples()):
        color = "#e45756" if row.OR > 1 else "#4c78a8"
        ax.errorbar(
            row.OR,
            i,
            xerr=[[max(0, row.OR - row.OR_low)], [max(0, row.OR_high - row.OR)]],
            fmt="o",
            color=color,
            capsize=3,
            markersize=7,
        )
        ax.text(row.OR_high * 1.06, i, f"OR={row.OR:.2f}", va="center", fontsize=9, color=color)
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels([label_map[f] for f in plot_df["feature"]])
    ax.axvline(1, color="k", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("OR（对数坐标）")
    ax.set_title("1B 高血脂风险关键指标", pad=22)
    ax.text(
        0,
        1.06,
        "红色表示风险增加，蓝色表示保护方向；对数坐标便于同时展示强弱差异",
        transform=ax.transAxes,
        fontsize=10,
        color="#555555",
    )
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "problem1_q1b_key_or_log.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_q1c_or_focus() -> Path:
    df = _load_csv("q1c_constitution_logit.csv")
    plot_df = df[df["feature"].str.startswith("dummy_")].copy()
    name_map = {
        "dummy_s_qixu": "气虚质",
        "dummy_s_yangxu": "阳虚质",
        "dummy_s_yinxu": "阴虚质",
        "dummy_s_tanshi": "痰湿质",
        "dummy_s_shire": "湿热质",
        "dummy_s_xueyu": "血瘀质",
        "dummy_s_qiyu": "气郁质",
        "dummy_s_teping": "特禀质",
    }
    plot_df["constitution"] = plot_df["feature"].map(name_map)
    plot_df = plot_df.sort_values("OR", ascending=True)
    highlight = {"阳虚质", "痰湿质", "气郁质"}

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for i, row in enumerate(plot_df.itertuples()):
        if row.constitution == "阳虚质":
            color = "#e45756"
        elif row.constitution == "痰湿质":
            color = "#f28e2b"
        elif row.constitution == "气郁质":
            color = "#4c78a8"
        else:
            color = "#bab0ac"
        ax.errorbar(
            row.OR,
            i,
            xerr=[[max(0, row.OR - row.OR_low)], [max(0, row.OR_high - row.OR)]],
            fmt="o",
            color=color,
            capsize=3,
            markersize=7,
        )
        if row.constitution in highlight:
            ax.text(row.OR_high + 0.04, i, f"OR={row.OR:.2f}", va="center", fontsize=9, color=color)
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df["constitution"])
    ax.axvline(1, color="k", lw=0.8, ls="--")
    ax.set_xlabel("OR（以平和质为参考）")
    ax.set_title("1C 九种体质的相对风险方向", pad=22)
    ax.text(
        0,
        1.06,
        "红色为最高风险体质，橙色为重点干预体质，蓝色为最低风险体质",
        transform=ax.transAxes,
        fontsize=10,
        color="#555555",
    )
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "problem1_q1c_or_focus.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_q1b_earlywarning_focus() -> Path:
    df = _load_csv("q1b_warning_sensitivity.csv")
    label_map = {
        "glucose": "空腹血糖",
        "uric_acid": "血尿酸",
        "BMI": "BMI",
        "ACT_total": "活动总分",
    }
    plot_df = df[df["feature"].isin(label_map)].copy()
    plot_df["highlight"] = plot_df["feature"].eq("uric_acid")
    plot_df["sort_key"] = plot_df["highlight"].astype(int) * 10 + plot_df["OR"]
    plot_df = plot_df.sort_values("sort_key")

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for i, row in enumerate(plot_df.itertuples()):
        color = "#e45756" if row.highlight else "#bab0ac"
        ax.errorbar(
            row.OR,
            i,
            xerr=[[max(0, row.OR - row.OR_low)], [max(0, row.OR_high - row.OR)]],
            fmt="o",
            color=color,
            capsize=3,
            markersize=7,
        )
        if row.highlight:
            ax.text(row.OR_high + 0.02, i, f"OR={row.OR:.3f}", va="center", fontsize=10, color=color)
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels([label_map[f] for f in plot_df["feature"]])
    ax.axvline(1, color="k", lw=0.8, ls="--")
    ax.set_xlabel("OR")
    ax.set_title("1B 剔除血脂定义项后的辅助预警指标", pad=22)
    ax.text(
        0,
        1.06,
        "仅血尿酸保留稳定风险信号，适合作为提前预警的辅助指标",
        transform=ax.transAxes,
        fontsize=10,
        color="#555555",
    )
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "problem1_q1b_earlywarning_focus.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_q1c_rate_rank() -> Path:
    df = _load_csv("q1c_crude_rate.csv").sort_values("rate", ascending=False).copy()
    color_map = {
        "阳虚质": "#e45756",
        "痰湿质": "#f28e2b",
        "气郁质": "#4c78a8",
    }
    colors = [color_map.get(name, "#bab0ac") for name in df["constitution"]]
    rates = df["rate"].to_numpy() * 100

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    bars = ax.bar(df["constitution"], rates, color=colors, edgecolor="none")
    ax.set_ylim(70, 88.5)
    ax.set_ylabel("高血脂发生率（%）")
    ax.set_title("1C 九种体质高血脂风险排序", pad=22)
    ax.text(
        0,
        1.06,
        "红色为最高风险体质，橙色为重点干预体质，蓝色为最低风险体质",
        transform=ax.transAxes,
        fontsize=10,
        color="#555555",
    )
    ax.grid(axis="y", alpha=0.2)
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, rate + 0.25, f"{rate:.1f}%", ha="center", va="bottom", fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "problem1_q1c_rate_rank.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    cfg = load_config()
    setup_matplotlib_zh(cfg.get("fonts", []))
    ensure_dir(FIG_DIR)

    outputs = [
        plot_q1a_auxiliary_focus(),
        plot_q1a_full_rank(),
        plot_q1b_key_or_log(),
        plot_q1b_earlywarning_focus(),
        plot_q1c_rate_rank(),
        plot_q1c_or_focus(),
    ]
    for path in outputs:
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
