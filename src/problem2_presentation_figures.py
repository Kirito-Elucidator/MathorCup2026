"""Presentation-focused figures for problem2.md.

These figures reuse existing Q2 outputs and only package them for the final
report narrative. They do not alter any underlying model results.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .utils import ROOT, ensure_dir, get_cfg_path, load_config, setup_matplotlib_zh


CFG = load_config()
TABLES_DIR = get_cfg_path(CFG, "tables_dir")
FIG_DIR = get_cfg_path(CFG, "presentation_figures_dir")
TITLE_PAD = 28
SUBTITLE_Y = 1.02
AX_TOP = 0.90
FIG_TITLE_Y = 0.99
FIG_SUBTITLE_Y = 0.91
FIG_TOP = 0.80


def _load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / name)


def _load_json(name: str) -> dict:
    return json.loads((TABLES_DIR / name).read_text(encoding="utf-8"))


def _apply_ax_title_and_note(fig: plt.Figure, ax: plt.Axes, title: str, note: str, *, rect_bottom: float = 0.0) -> None:
    ax.set_title(title, pad=TITLE_PAD)
    ax.text(
        0,
        SUBTITLE_Y,
        note,
        transform=ax.transAxes,
        fontsize=10,
        color="#555555",
        va="bottom",
    )
    fig.tight_layout(rect=[0, rect_bottom, 1, AX_TOP])


def _apply_fig_title_and_note(fig: plt.Figure, title: str, note: str) -> None:
    fig.suptitle(title, fontsize=16, weight="bold", y=FIG_TITLE_Y)
    fig.text(
        0.5,
        FIG_SUBTITLE_Y,
        note,
        ha="center",
        fontsize=10.5,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0, 1, FIG_TOP])


def _draw_box(ax, x: float, y: float, w: float, h: float, color: str, title: str, lines: list[str]) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        facecolor=color,
        edgecolor="none",
        alpha=0.97,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.76, title, ha="center", va="center", fontsize=14, weight="bold", color="#1f1f1f")
    for idx, line in enumerate(lines):
        ax.text(x + w / 2, y + h * (0.53 - idx * 0.16), line, ha="center", va="center", fontsize=11, color="#1f1f1f")


def plot_problem2_model_framework() -> Path:
    meta = _load_json("q2_two_stage_thresholds.json")
    low_n = meta["level_counts"]["低"]
    med_n = meta["level_counts"]["中"]
    high_n = meta["level_counts"]["高"]
    low_rate = meta["level_pos_rate"]["低"]
    med_rate = meta["level_pos_rate"]["中"]
    high_rate = meta["level_pos_rate"]["高"]
    tau = meta["stage2_tau_youden"]
    auc = meta["stage2_cv_auc_mean"]

    fig, ax = plt.subplots(figsize=(12.8, 7.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.95,
        "问题 2 正式主线：双阶递进式三级风险金字塔模型",
        ha="center",
        va="center",
        fontsize=18,
        weight="bold",
    )
    ax.text(
        0.5,
        0.91,
        "先用硬规则锁定紧凑高危池，再在非高危人群中完成中低分流",
        ha="center",
        va="center",
        fontsize=11.5,
        color="#555555",
    )

    _draw_box(
        ax,
        0.05,
        0.42,
        0.19,
        0.20,
        "#d9edf7",
        "全体样本",
        ["1000 例中老年患者", "高血脂阳性率 79.3%", "目标：构建低/中/高三级分层"],
    )
    _draw_box(
        ax,
        0.32,
        0.60,
        0.32,
        0.23,
        "#fde0c5",
        "阶段 1：硬规则高危筛查",
        ["至少 3 项血脂异常", "或 任一异常 + 高痰湿 + 低活动", "作用：形成紧凑高危池"],
    )
    _draw_box(
        ax,
        0.72,
        0.60,
        0.22,
        0.23,
        "#f6b2a9",
        "高风险层",
        [f"{high_n} 人（{high_n / 1000:.1%}）", f"阳性率 {high_rate:.1%}", "优先干预与重点随访"],
    )
    _draw_box(
        ax,
        0.355,
        0.27,
        0.29,
        0.18,
        "#fff0b3",
        "阶段 2：非高危再分流",
        ["去除 TC/TG/LDL-C/HDL-C", "Early-warning Logistic", f"Youden 阈值 τ={tau:.3f}，CV AUC={auc:.3f}"],
    )
    _draw_box(
        ax,
        0.07,
        0.02,
        0.22,
        0.17,
        "#cdeccf",
        "相对低风险层",
        [f"{low_n} 人（{low_n / 1000:.1%}）", f"阳性率 {low_rate:.1%}", "常规监测与生活方式管理"],
    )
    _draw_box(
        ax,
        0.71,
        0.02,
        0.22,
        0.17,
        "#ffd59e",
        "中风险层",
        [f"{med_n} 人（{med_n / 1000:.1%}）", f"阳性率 {med_rate:.1%}", "建议复查并升级干预"],
    )

    arrows = [
        ((0.24, 0.52), (0.32, 0.70), "全部样本进入阶段 1"),
        ((0.64, 0.72), (0.72, 0.72), "直接判为高风险"),
        ((0.50, 0.60), (0.50, 0.45), "非高危样本 892 人进入阶段 2"),
    ]
    for start, end, text in arrows:
        arrow = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, lw=1.6, color="#555555")
        ax.add_patch(arrow)
        mid_x = (start[0] + end[0]) / 2
        mid_y = (start[1] + end[1]) / 2
        ax.text(mid_x, mid_y + 0.03, text, ha="center", va="center", fontsize=10, color="#555555")

    split_arrows = [
        ((0.43, 0.27), (0.26, 0.24)),
        ((0.57, 0.27), (0.81, 0.24)),
    ]
    for start, end in split_arrows:
        arrow = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, lw=1.6, color="#555555")
        ax.add_patch(arrow)

    ax.text(0.50, 0.13, "按阶段 2 阈值进一步划分为中风险层与相对低风险层", ha="center", fontsize=10, color="#555555")

    ax.text(
        0.5,
        0.01,
        "完整集 Logistic 与 CART 仅用于证明判定式泄漏存在，不承担正式三级预警答案。",
        ha="center",
        va="bottom",
        fontsize=10,
        color="#666666",
    )

    fig.tight_layout()
    out = FIG_DIR / "problem2_model_framework.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_problem2_two_stage_outcome() -> Path:
    df = _load_csv("q2_two_stage_level_positive_rate.csv").copy()
    order = ["低", "中", "高"]
    df["two_stage_level"] = pd.Categorical(df["two_stage_level"], categories=order, ordered=True)
    df = df.sort_values("two_stage_level")

    colors = ["#59a14f", "#f3a530", "#e15759"]
    counts = df["count"].to_numpy()
    rates = df["pos_rate"].to_numpy()
    total_n = int(counts.sum())
    baseline = 0.793

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9))

    ax = axes[0]
    bars = ax.bar(order, counts, color=colors, edgecolor="none")
    ax.set_title("三级分层人数分布", pad=18)
    ax.set_ylabel("样本数")
    ax.grid(axis="y", alpha=0.18)
    ax.set_ylim(0, max(counts) * 1.22)
    for bar, value in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(counts) * 0.03,
            f"{value} ({value / total_n:.1%})",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax = axes[1]
    bars = ax.bar(order, rates, color=colors, edgecolor="none")
    ax.axhline(baseline, ls="--", lw=1.0, color="#4d4d4d", label="全样本阳性率 79.3%")
    ax.set_title("各层阳性率单调上升", pad=18)
    ax.set_ylabel("P(y=1)")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.18)
    for bar, value in zip(bars, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.025,
            f"{value:.1%}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.legend(frameon=False, loc="upper left")

    _apply_fig_title_and_note(
        fig,
        "双阶递进式三级风险金字塔模型的分层效果",
        "高风险层仅占 10.8%，但阳性率达到 100.0%，同时保持低 < 中 < 高的清晰梯度。",
    )
    out = FIG_DIR / "problem2_two_stage_outcome.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_problem2_core_itemsets() -> Path:
    df = _load_csv("q2_high_risk_itemsets.csv").copy()
    preferred = [
        "TC异常 ∧ TG异常",
        "TC异常 ∧ TG异常 ∧ 老年(>=60)",
        "TC异常 ∧ TG异常 ∧ 中活动(40-60)",
        "LDL异常 ∧ TG异常",
        "TG异常 ∧ 低活动(ACT<40)",
    ]
    plot_df = df[df["itemset"].isin(preferred)].copy()
    plot_df["order"] = plot_df["itemset"].map({name: idx for idx, name in enumerate(preferred)})
    plot_df = plot_df.sort_values("order", ascending=False)

    label_map = {
        "TC异常 ∧ TG异常": "TC异常 ∧ TG异常",
        "TC异常 ∧ TG异常 ∧ 老年(>=60)": "TC异常 ∧ TG异常 ∧ 老年",
        "TC异常 ∧ TG异常 ∧ 中活动(40-60)": "TC异常 ∧ TG异常 ∧ 中活动",
        "LDL异常 ∧ TG异常": "LDL异常 ∧ TG异常",
        "TG异常 ∧ 低活动(ACT<40)": "TG异常 ∧ 低活动",
    }
    colors = ["#f28e2b", "#f3a530", "#f3a530", "#76b7b2", "#59a14f"]
    lift = plot_df["lift"].to_numpy()
    conf = plot_df["P(high|itemset)"].to_numpy()
    y = np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    bars = ax.barh(y, lift, color=colors[: len(plot_df)], edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels([label_map.get(name, name) for name in plot_df["itemset"]])
    ax.set_xlabel("Lift（相对全样本的高风险富集倍数）")
    _apply_ax_title_and_note(
        fig,
        ax,
        "高风险端真正富集的核心特征组合",
        "主富集模式集中在血脂双异常及其与年龄、活动状态的共现，而不是痰湿体质本身。",
        rect_bottom=0.02,
    )
    ax.set_xlim(0, max(lift) * 1.22)
    ax.grid(axis="x", alpha=0.18)
    for bar, value, p_high in zip(bars, lift, conf):
        ax.text(
            value + 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"lift={value:.2f}，P(高|组合)={p_high:.3f}",
            va="center",
            fontsize=9.5,
        )

    tanshi_row = df[df["itemset"] == "痰湿体质"]
    if not tanshi_row.empty:
        tanshi_lift = float(tanshi_row.iloc[0]["lift"])
        ax.text(
            0.98,
            -0.16,
            f"对照：痰湿体质的 lift={tanshi_lift:.3f} < 1，说明其更适合作为管理升级条件，而非首要富集组合。",
            transform=ax.transAxes,
            ha="right",
            fontsize=10,
            color="#666666",
        )

    out = FIG_DIR / "problem2_core_itemsets.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    setup_matplotlib_zh(CFG.get("fonts", []))
    ensure_dir(FIG_DIR)

    outputs = [
        plot_problem2_model_framework(),
        plot_problem2_two_stage_outcome(),
        plot_problem2_core_itemsets(),
    ]
    for path in outputs:
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
