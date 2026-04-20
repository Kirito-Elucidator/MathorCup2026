"""Problem 3: 6-month intervention optimisation for 痰湿 (constitution=5) patients.

Decision variables (Phase 3a — period-fixed strategy):
  · k ∈ {1,2,3}     activity intensity (10/20/30 min/session; cost 3/5/8 元/次)
  · f ∈ {1..10}     weekly frequency
  · ℓ_m ∈ {1,2,3}   TCM level **auto-mapped** from the month's starting 痰湿积分
                    (<59 → 1, 59–61 → 2, ≥62 → 3; cost 30/80/130 元/月)

Dynamics (题目口径)::
    d(k, f) = 0                                    if f < 5
    d(k, f) = 0.03·(k-1) + 0.01·(f-5)              if f ≥ 5
    s_{m+1} = s_m · (1 - d)          (6 months × 4 weeks)

Monthly cost (we model the suggested cap as a budget constraint)::
    C_m = TCM_cost[ℓ_m] + 4 · f · ACT_cost[k]
    TotalCost = Σ_m C_m ≤ 2000   (modeled management cap)

Age constraint: 40–59 → k ∈ {1,2,3}; 60–79 → k ∈ {1,2}; 80–89 → k = 1.
Activity constraint: ACT<40 → k=1; 40–59 → k∈{1,2}; ≥60 → k∈{1,2,3}.

For each 痰湿 patient we **enumerate all feasible (k,f)** (≤ 30 combos),
simulate 24 weeks, and pick the one minimising s^{TS}_6 subject to
TotalCost ≤ 2000. Ties broken by lower cost.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .preprocess import build_clean_dataset
from .utils import ensure_dir, load_config, setup_logger, setup_matplotlib_zh


# Cost tables (kept in code for transparency; config holds the authoritative copy)
TCM_COST = {1: 30, 2: 80, 3: 130}
ACT_COST = {1: 3, 2: 5, 3: 8}
ACT_MINUTES = {1: 10, 2: 20, 3: 30}
WEEKS_PER_MONTH = 4
TOTAL_MONTHS = 6
BUDGET = 2000
BALANCED_EFFECTIVENESS_RATIO = 0.85


def tcm_level_from_score(s: float) -> int:
    """s<59→1, 59≤s<62→2, s≥62→3."""
    if s < 59:
        return 1
    if s < 62:
        return 2
    return 3


def drop_rate(k: int, f: int, a: float = 0.03, b: float = 0.01) -> float:
    if f < 5:
        return 0.0
    return a * (k - 1) + b * (f - 5)


def age_allowed_k(age_group: int) -> set[int]:
    # age_group 1=40-49, 2=50-59, 3=60-69, 4=70-79, 5=80-89
    if age_group in (1, 2):
        return {1, 2, 3}
    if age_group in (3, 4):
        return {1, 2}
    return {1}


def act_allowed_k(act: float) -> set[int]:
    if act < 40:
        return {1}
    if act < 60:
        return {1, 2}
    return {1, 2, 3}


#: 主版本 f 上限：回到题面 `freq_range=[1,10]`。每日至多 1 次（f≤7）与
#: 每周 10 次作为敏感性维度对比（见 frequency_sensitivity()）。
FREQ_MAX = 10


def feasible_actions(age_group: int, act_score: float,
                     freq_max: int = FREQ_MAX) -> list[tuple[int, int]]:
    ks = age_allowed_k(age_group) & act_allowed_k(act_score)
    return [(k, f) for k in sorted(ks) for f in range(1, freq_max + 1)]


def simulate(
    s0: float,
    k: int,
    f: int,
    months: int = TOTAL_MONTHS,
    a: float = 0.03,
    b: float = 0.01,
) -> dict:
    """Run 6-month simulation under fixed (k,f).  Returns dict with trajectory,
    monthly costs (including auto-mapped TCM level), and total cost."""
    d = drop_rate(k, f, a=a, b=b)
    s = s0
    trajectory: list[float] = [s]
    monthly_costs: list[float] = []
    monthly_tcm_levels: list[int] = []
    for _ in range(months):
        level = tcm_level_from_score(s)
        cost = TCM_COST[level] + WEEKS_PER_MONTH * f * ACT_COST[k]
        monthly_tcm_levels.append(level)
        monthly_costs.append(cost)
        s = s * (1.0 - d)
        trajectory.append(s)
    return {
        "k": k,
        "f": f,
        "drop_rate_monthly": d,
        "s_trajectory": trajectory,
        "s_final": trajectory[-1],
        "s_reduction": s0 - trajectory[-1],
        "s_reduction_pct": (s0 - trajectory[-1]) / s0 if s0 > 0 else 0.0,
        "tcm_levels": monthly_tcm_levels,
        "monthly_costs": monthly_costs,
        "total_cost": float(sum(monthly_costs)),
        "activity_minutes_total": ACT_MINUTES[k] * f * WEEKS_PER_MONTH * months,
    }


def optimize_patient(row: pd.Series, freq_max: int = FREQ_MAX) -> dict:
    """Find (k*, f*) minimising s6 with TotalCost ≤ 2000; tie-break by lower cost."""
    s0 = float(row["s_tanshi"])
    age_group = int(row["age_group"])
    act = float(row["ACT_total"])
    actions = feasible_actions(age_group, act, freq_max=freq_max)

    all_results: list[dict] = []
    for k, f in actions:
        r = simulate(s0, k, f)
        r["sample_id"] = int(row["sample_id"])
        r["s0"] = s0
        r["age_group"] = age_group
        r["ACT_total"] = act
        r["feasible_budget"] = r["total_cost"] <= BUDGET
        all_results.append(r)

    feas = [r for r in all_results if r["feasible_budget"]]
    if not feas:
        # Degenerate: not possible under this budget — pick lowest-cost action
        chosen = min(all_results, key=lambda r: r["total_cost"])
        chosen["optimal_note"] = "no-feasible-under-budget"
    else:
        chosen = min(feas, key=lambda r: (r["s_final"], r["total_cost"]))
        chosen["optimal_note"] = "optimal"
    return {"chosen": chosen, "all": all_results}


def run_optimization(df: pd.DataFrame, logger,
                     freq_max: int = FREQ_MAX) -> tuple[pd.DataFrame, pd.DataFrame]:
    tanshi = df[df["constitution_label"] == 5].copy().reset_index(drop=True)
    logger.info("痰湿 cohort n=%d（freq_max=%d）", len(tanshi), freq_max)

    chosen_rows: list[dict] = []
    all_rows: list[dict] = []
    for _, row in tanshi.iterrows():
        res = optimize_patient(row, freq_max=freq_max)
        chosen_rows.append(res["chosen"])
        all_rows.extend(res["all"])

    def flatten(r: dict) -> dict:
        return {
            "sample_id": r["sample_id"],
            "age_group": r["age_group"],
            "ACT_total": r["ACT_total"],
            "s0": r["s0"],
            "k": r["k"],
            "f": r["f"],
            "drop_rate_monthly": r["drop_rate_monthly"],
            "s_final": r["s_final"],
            "s_reduction": r["s_reduction"],
            "s_reduction_pct": r["s_reduction_pct"],
            "total_cost": r["total_cost"],
            "feasible_budget": r.get("feasible_budget", True),
            "optimal_note": r.get("optimal_note", ""),
            **{f"s_m{m}": r["s_trajectory"][m] for m in range(TOTAL_MONTHS + 1)},
            **{f"cost_m{m+1}": r["monthly_costs"][m] for m in range(TOTAL_MONTHS)},
            **{f"tcm_m{m+1}": r["tcm_levels"][m] for m in range(TOTAL_MONTHS)},
        }

    chosen_df = pd.DataFrame([flatten(r) for r in chosen_rows])
    all_df = pd.DataFrame([flatten(r) for r in all_rows])
    return chosen_df, all_df


def add_plan_buckets(df: pd.DataFrame) -> pd.DataFrame:
    """Add paper-facing buckets for summarising patient-feature to plan mappings."""
    d = df.copy()
    d["s0_bucket"] = pd.cut(
        d["s0"], bins=[-np.inf, 50, 55, 59, 62, np.inf],
        labels=["<50", "50-54", "55-58", "59-61", ">=62"],
    )
    d["ACT_bucket"] = pd.cut(
        d["ACT_total"], bins=[-np.inf, 40, 60, np.inf],
        labels=["<40", "40-59", ">=60"],
    )
    return d


def feature_to_plan_mapping(chosen_df: pd.DataFrame) -> pd.DataFrame:
    """Group optimal (k,f) by (age_group, s0 bucket, ACT bucket); return plan mode."""
    d = add_plan_buckets(chosen_df)
    grp = (
        d.groupby(["age_group", "s0_bucket", "ACT_bucket"], observed=True)
        .agg(
            n=("sample_id", "count"),
            k_mode=("k", lambda x: int(x.mode().iloc[0])),
            f_mode=("f", lambda x: int(x.mode().iloc[0])),
            s_final_mean=("s_final", "mean"),
            total_cost_mean=("total_cost", "mean"),
            s_reduction_pct_mean=("s_reduction_pct", "mean"),
        )
        .reset_index()
    )
    return grp


def pareto_and_balanced_plans(
    all_df: pd.DataFrame,
    effectiveness_ratio: float = BALANCED_EFFECTIVENESS_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract each patient's Pareto front and a lower-cost balanced plan.

    The balanced plan is defined as the minimum-cost Pareto-feasible action whose
    reduction reaches at least `effectiveness_ratio` of that patient's best
    achievable reduction under the modeled budget cap.
    """
    pareto_rows: list[pd.DataFrame] = []
    balanced_rows: list[dict] = []

    for sample_id, patient_df in all_df.groupby("sample_id", sort=True):
        feas = patient_df[patient_df["feasible_budget"]].copy()
        if feas.empty:
            continue

        costs = feas["total_cost"].to_numpy()
        finals = feas["s_final"].to_numpy()
        dominated = np.zeros(len(feas), dtype=bool)
        for i in range(len(feas)):
            dominated[i] = np.any(
                (costs <= costs[i])
                & (finals <= finals[i])
                & ((costs < costs[i]) | (finals < finals[i]))
            )
        feas["is_pareto"] = ~dominated
        front = feas[feas["is_pareto"]].copy().sort_values(["total_cost", "s_final"])
        front["pareto_rank"] = np.arange(1, len(front) + 1)
        pareto_rows.append(front)

        optimal = front.sort_values(["s_final", "total_cost"]).iloc[0]
        target_reduction = float(optimal["s_reduction"]) * effectiveness_ratio
        balanced = (
            front[front["s_reduction"] >= target_reduction]
            .sort_values(["total_cost", "s_final"])
            .iloc[0]
            .copy()
        )
        balanced["optimal_k"] = int(optimal["k"])
        balanced["optimal_f"] = int(optimal["f"])
        balanced["optimal_s_final"] = float(optimal["s_final"])
        balanced["optimal_total_cost"] = float(optimal["total_cost"])
        balanced["optimal_reduction_pct"] = float(optimal["s_reduction_pct"])
        balanced["effectiveness_target_ratio"] = effectiveness_ratio
        balanced["target_reduction"] = target_reduction
        balanced["cost_saving"] = float(optimal["total_cost"] - balanced["total_cost"])
        balanced["cost_saving_pct"] = (
            balanced["cost_saving"] / float(optimal["total_cost"])
            if float(optimal["total_cost"]) > 0
            else 0.0
        )
        balanced["reduction_retention_ratio"] = (
            float(balanced["s_reduction"]) / float(optimal["s_reduction"])
            if float(optimal["s_reduction"]) > 0
            else 0.0
        )
        balanced["s_final_gap"] = float(balanced["s_final"] - optimal["s_final"])
        balanced_rows.append(dict(balanced))

    pareto_df = (
        pd.concat(pareto_rows, ignore_index=True)
        if pareto_rows
        else pd.DataFrame(columns=list(all_df.columns) + ["is_pareto", "pareto_rank"])
    )
    balanced_df = pd.DataFrame(balanced_rows)
    return pareto_df, balanced_df


def sample_report(
    chosen_df: pd.DataFrame,
    balanced_df: pd.DataFrame,
    all_df: pd.DataFrame,
    ids: list[int],
) -> str:
    lines = ["# 样本 1 / 2 / 3 的疗效优先与经济均衡方案\n"]
    for sid in ids:
        sub = chosen_df[chosen_df["sample_id"] == sid]
        if sub.empty:
            lines.append(f"## 样本 ID={sid}: 非痰湿体质，本题不适用。\n")
            continue
        r = sub.iloc[0]
        b = balanced_df[balanced_df["sample_id"] == sid].iloc[0]
        lines.append(f"## 样本 ID={sid}")
        lines.append(
            f"- 初始痰湿积分 s0 = {r['s0']:.0f}；年龄组 {int(r['age_group'])}；"
            f"活动量表总分 {r['ACT_total']:.0f}"
        )
        lines.append(
            f"- **最优方案**：活动强度 k*={int(r['k'])}（每次 {ACT_MINUTES[int(r['k'])]} 分钟），"
            f"每周频次 f*={int(r['f'])} 次"
        )
        lines.append(
            f"- 预期月下降率 d = {r['drop_rate_monthly']:.3f}；"
            f"6 月末积分 s6 = {r['s_final']:.2f}（累计下降 "
            f"{r['s_reduction']:.2f}，约 {r['s_reduction_pct']:.1%}）"
        )
        lines.append(
            f"- 总成本 = {r['total_cost']:.0f} 元（预算 ≤ {BUDGET}）；"
            f"月调理级别序列 = {[int(r[f'tcm_m{m+1}']) for m in range(TOTAL_MONTHS)]}"
        )
        lines.append(
            f"- **经济均衡方案**：k={int(b['k'])}，f={int(b['f'])}；"
            f"s6 = {b['s_final']:.2f}，总成本 = {b['total_cost']:.0f} 元；"
            f"较疗效优先节省 {b['cost_saving']:.0f} 元，保留 "
            f"{b['reduction_retention_ratio']:.1%} 的降幅"
        )
        # top 5 candidate comparison — hand-render Markdown to avoid tabulate dep
        cand = all_df[(all_df["sample_id"] == sid) & (all_df["feasible_budget"])].copy()
        cand = cand.sort_values(["s_final", "total_cost"]).head(5)
        lines.append("\n前 5 组候选（按 s6 升序，再按成本升序）：\n")
        lines.append("| k | f | d | s6 | total_cost |")
        lines.append("|---|---|---|---|---|")
        for _, c in cand.iterrows():
            lines.append(
                f"| {int(c['k'])} | {int(c['f'])} | "
                f"{c['drop_rate_monthly']:.3f} | {c['s_final']:.2f} | "
                f"{c['total_cost']:.0f} |"
            )
        lines.append("")
    return "\n".join(lines)


def plot_plan_distribution(chosen_df: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    k_counts = chosen_df["k"].value_counts().sort_index()
    ax.bar(k_counts.index.astype(str), k_counts.values, color="#4c78a8")
    for i, v in enumerate(k_counts.values):
        ax.text(i, v + 1, str(v), ha="center")
    ax.set_title("最优活动强度 k* 分布（痰湿 cohort）")
    ax.set_xlabel("k*"); ax.set_ylabel("患者数")

    ax = axes[1]
    f_counts = chosen_df["f"].value_counts().sort_index()
    ax.bar(f_counts.index.astype(str), f_counts.values, color="#f28e2b")
    for i, v in enumerate(f_counts.values):
        ax.text(i, v + 1, str(v), ha="center")
    ax.set_title("最优周频次 f* 分布")
    ax.set_xlabel("f*"); ax.set_ylabel("患者数")
    fig.tight_layout()
    fig.savefig(fig_dir / "q3_plan_distribution.png", dpi=150)
    plt.close(fig)


def plot_cost_vs_reduction(chosen_df: pd.DataFrame, fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sc = ax.scatter(
        chosen_df["total_cost"], chosen_df["s_reduction_pct"] * 100,
        c=chosen_df["k"], cmap="viridis", s=34, alpha=0.85, edgecolor="white",
    )
    cb = plt.colorbar(sc, ax=ax, ticks=[1, 2, 3])
    cb.set_label("活动强度 k*")
    ax.axvline(BUDGET, linestyle="--", color="#c0392b", lw=0.8, label="预算 2000")
    ax.set_xlabel("6 月总成本 (元)")
    ax.set_ylabel("痰湿积分下降幅度 (%)")
    ax.set_title("疗效优先方案：总成本 vs 下降幅度（痰湿 cohort）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "q3_pareto_cost_vs_reduction.png", dpi=150)
    plt.close(fig)


def plot_balanced_tradeoff(
    chosen_df: pd.DataFrame,
    balanced_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    merged = chosen_df.merge(
        balanced_df[["sample_id", "total_cost", "s_reduction_pct"]],
        on="sample_id",
        suffixes=("_opt", "_bal"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))

    ax = axes[0]
    ax.scatter(
        merged["total_cost_opt"], merged["total_cost_bal"],
        c="#4c78a8", alpha=0.75, s=28, edgecolor="white",
    )
    lo = min(merged["total_cost_opt"].min(), merged["total_cost_bal"].min())
    hi = max(merged["total_cost_opt"].max(), merged["total_cost_bal"].max())
    ax.plot([lo, hi], [lo, hi], "--", color="#777", lw=1)
    ax.set_xlabel("疗效优先方案成本 (元)")
    ax.set_ylabel("经济均衡方案成本 (元)")
    ax.set_title("经济均衡方案显著降本")
    ax.text(
        0.04, 0.96,
        f"平均节省 {merged['total_cost_opt'].sub(merged['total_cost_bal']).mean():.0f} 元",
        transform=ax.transAxes, va="top", fontsize=10,
    )

    ax = axes[1]
    ax.scatter(
        merged["s_reduction_pct_opt"] * 100, merged["s_reduction_pct_bal"] * 100,
        c="#f28e2b", alpha=0.75, s=28, edgecolor="white",
    )
    lo = min(merged["s_reduction_pct_opt"].min(), merged["s_reduction_pct_bal"].min()) * 100
    hi = max(merged["s_reduction_pct_opt"].max(), merged["s_reduction_pct_bal"].max()) * 100
    ax.plot([lo, hi], [lo, hi], "--", color="#777", lw=1)
    ax.set_xlabel("疗效优先方案降幅 (%)")
    ax.set_ylabel("经济均衡方案降幅 (%)")
    ax.set_title("经济均衡方案保留大部分疗效")
    retention = (
        merged["s_reduction_pct_bal"] / merged["s_reduction_pct_opt"].replace(0, np.nan)
    ).mean()
    ax.text(
        0.04, 0.96,
        f"平均保留 {retention:.1%} 的降幅",
        transform=ax.transAxes, va="top", fontsize=10,
    )

    fig.tight_layout()
    fig.savefig(fig_dir / "q3_balanced_tradeoff.png", dpi=150)
    plt.close(fig)


def frequency_sensitivity(
    df: pd.DataFrame, logger, tables_dir: Path, fig_dir: Path,
    freq_maxes: tuple[int, ...] = (5, 7, 10),
    sample_ids: tuple[int, ...] = (1, 2, 3),
) -> pd.DataFrame:
    """批1：跑 f_max∈{5,7,10}，输出 cohort-level 与样本 1/2/3 的对比表。

    不改主 pipeline 的最优解（主版本 = FREQ_MAX=10）。此函数只负责
    生成敏感性对照数据。
    """
    rows = []
    sample_rows = []
    for fmax in freq_maxes:
        chosen_df, _ = run_optimization(df, logger, freq_max=fmax)
        n = len(chosen_df)
        feas_ct = int(chosen_df["feasible_budget"].sum())
        rows.append({
            "freq_max": fmax,
            "n_cohort": n,
            "n_feasible": feas_ct,
            "n_feasible_pct": feas_ct / n if n else 0.0,
            "k1_count": int((chosen_df["k"] == 1).sum()),
            "k2_count": int((chosen_df["k"] == 2).sum()),
            "k3_count": int((chosen_df["k"] == 3).sum()),
            "f_mode": int(chosen_df["f"].mode().iloc[0]),
            "f_mean": float(chosen_df["f"].mean()),
            "total_cost_mean": float(chosen_df["total_cost"].mean()),
            "total_cost_max": float(chosen_df["total_cost"].max()),
            "reduction_pct_mean": float(chosen_df["s_reduction_pct"].mean()),
            "reduction_pct_max": float(chosen_df["s_reduction_pct"].max()),
        })
        for sid in sample_ids:
            sub = chosen_df[chosen_df["sample_id"] == sid]
            if sub.empty:
                continue
            r = sub.iloc[0]
            sample_rows.append({
                "freq_max": fmax,
                "sample_id": sid,
                "s0": float(r["s0"]),
                "age_group": int(r["age_group"]),
                "ACT_total": float(r["ACT_total"]),
                "k_star": int(r["k"]),
                "f_star": int(r["f"]),
                "d_monthly": float(r["drop_rate_monthly"]),
                "s6": float(r["s_final"]),
                "reduction_pct": float(r["s_reduction_pct"]),
                "total_cost": float(r["total_cost"]),
            })

    out = pd.DataFrame(rows)
    out.to_csv(tables_dir / "q3_freq_sensitivity.csv",
               index=False, encoding="utf-8-sig")
    sample_out = pd.DataFrame(sample_rows)
    sample_out.to_csv(tables_dir / "q3_freq_sensitivity_samples.csv",
                      index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    ax = axes[0]
    ax.bar(out["freq_max"].astype(str),
           out["reduction_pct_mean"] * 100, color="#4c78a8",
           label="cohort 均值")
    ax.bar(out["freq_max"].astype(str),
           out["reduction_pct_max"] * 100, color="#f28e2b",
           alpha=0.45, label="cohort 最大")
    for i, (m, mx) in enumerate(zip(out["reduction_pct_mean"],
                                     out["reduction_pct_max"])):
        ax.text(i, m * 100 + 0.8, f"{m:.1%}", ha="center", fontsize=9)
    ax.set_xlabel("f 上限")
    ax.set_ylabel("6 月积分下降幅度 (%)")
    ax.set_title("批1 — f 上限敏感性（痰湿 cohort, n=278）")
    ax.legend()

    ax = axes[1]
    colors = {1: "#1b9e77", 2: "#d95f02", 3: "#7570b3"}
    for sid in sample_ids:
        sub = sample_out[sample_out["sample_id"] == sid]
        ax.plot(sub["freq_max"], sub["reduction_pct"] * 100,
                "-o", label=f"样本 {sid}",
                color=colors.get(int(sub["k_star"].iloc[0]), "#333"))
    ax.set_xlabel("f 上限")
    ax.set_ylabel("下降幅度 (%)")
    ax.set_title("批1 — 样本 1/2/3 在不同 f 上限下的下降幅度")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "q3_freq_sensitivity.png", dpi=150)
    plt.close(fig)

    logger.info("批1 frequency_sensitivity:\n%s", out.to_string(index=False))
    logger.info("批1 sample sensitivity:\n%s", sample_out.to_string(index=False))
    return out


def plot_sample_trajectories(all_df: pd.DataFrame, ids: list[int], fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {1: "#1b9e77", 2: "#d95f02", 3: "#7570b3"}
    months = list(range(TOTAL_MONTHS + 1))
    for sid in ids:
        sub = all_df[all_df["sample_id"] == sid]
        if sub.empty:
            continue
        # Plot optimal trajectory for this sample
        best = sub[sub["feasible_budget"]].sort_values(["s_final", "total_cost"]).iloc[0]
        traj = [best[f"s_m{m}"] for m in months]
        ax.plot(months, traj, "-o", color=colors.get(int(best["k"]), "#333"),
                label=f"ID={sid}  k*={int(best['k'])}, f*={int(best['f'])}")
    ax.set_xlabel("月")
    ax.set_ylabel("痰湿积分 s^TS")
    ax.set_title("样本 1/2/3 — 最优方案下 6 个月轨迹")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "q3_sample_trajectories.png", dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    setup_matplotlib_zh(cfg.get("fonts", []))
    logger = setup_logger("q3", Path(cfg["paths"]["logs_dir"]) / "q3.log")
    tables_dir = ensure_dir(cfg["paths"]["tables_dir"])
    fig_dir = ensure_dir(cfg["paths"]["figures_dir"])

    df = build_clean_dataset(cfg, logger)

    chosen_df, all_df = run_optimization(df, logger)
    logger.info("Chosen plans: %d patients", len(chosen_df))
    logger.info("k* distribution: %s", chosen_df["k"].value_counts().sort_index().to_dict())
    logger.info("f* distribution: %s", chosen_df["f"].value_counts().sort_index().to_dict())
    logger.info("Total-cost stats: min=%.0f mean=%.0f max=%.0f",
                chosen_df["total_cost"].min(), chosen_df["total_cost"].mean(),
                chosen_df["total_cost"].max())
    logger.info("Reduction stats: mean=%.3f max=%.3f",
                chosen_df["s_reduction_pct"].mean(), chosen_df["s_reduction_pct"].max())

    chosen_df.to_csv(tables_dir / "q3_all_patients_plans.csv",
                     index=False, encoding="utf-8-sig")
    all_df.to_csv(tables_dir / "q3_full_enumeration.csv",
                  index=False, encoding="utf-8-sig")

    pareto_df, balanced_df = pareto_and_balanced_plans(all_df)
    pareto_df.to_csv(tables_dir / "q3_pareto_front.csv",
                     index=False, encoding="utf-8-sig")
    balanced_df.to_csv(tables_dir / "q3_balanced_plans.csv",
                       index=False, encoding="utf-8-sig")
    logger.info("Pareto-front rows=%d; balanced plans=%d", len(pareto_df), len(balanced_df))

    # Feature-to-plan mapping
    mapping = feature_to_plan_mapping(chosen_df)
    mapping.to_csv(tables_dir / "q3_feature_to_plan_mapping.csv",
                   index=False, encoding="utf-8-sig")
    logger.info("Feature->plan mapping rows=%d", len(mapping))

    # Sample 1/2/3 report
    report = sample_report(chosen_df, balanced_df, all_df, ids=[1, 2, 3])
    (tables_dir / "q3_sample_1_2_3.md").write_text(report, encoding="utf-8")
    logger.info("Sample 1/2/3 report written.")

    # Figures
    plot_plan_distribution(chosen_df, fig_dir)
    plot_cost_vs_reduction(chosen_df, fig_dir)
    plot_balanced_tradeoff(chosen_df, balanced_df, fig_dir)
    plot_sample_trajectories(all_df, [1, 2, 3], fig_dir)

    # 批1 — f 上限敏感性（5 / 7 / 10 对比）
    frequency_sensitivity(df, logger, tables_dir, fig_dir)


if __name__ == "__main__":
    main()
