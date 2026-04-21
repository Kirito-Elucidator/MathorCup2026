from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess import build_clean_dataset
from src.utils import load_config, setup_logger


TCM_COST = {1: 30, 2: 80, 3: 130}
ACT_COST = {1: 3, 2: 5, 3: 8}
WEEKS_PER_MONTH = 4
TOTAL_MONTHS = 6
BUDGET = 2000
FREQ_MAX = 10
BALANCED_RATIO = 0.85


def tcm_level(score: float) -> int:
    if score < 59:
        return 1
    if score < 62:
        return 2
    return 3


def drop_rate(k: int, f: int) -> float:
    if f < 5:
        return 0.0
    return 0.03 * (k - 1) + 0.01 * (f - 5)


def allowed_k(age_group: int, act_total: float) -> list[int]:
    if age_group in (1, 2):
        age_set = {1, 2, 3}
    elif age_group in (3, 4):
        age_set = {1, 2}
    else:
        age_set = {1}

    if act_total < 40:
        act_set = {1}
    elif act_total < 60:
        act_set = {1, 2}
    else:
        act_set = {1, 2, 3}

    return sorted(age_set & act_set)


def feasible_actions(age_group: int, act_total: float, freq_max: int = FREQ_MAX) -> list[tuple[int, int]]:
    return [(k, f) for k in allowed_k(age_group, act_total) for f in range(1, freq_max + 1)]


def simulate_plan(s0: float, k: int, f: int) -> dict[str, float | int | list[float]]:
    score = s0
    rate = drop_rate(k, f)
    trajectory = [score]
    month_cost = []

    for _ in range(TOTAL_MONTHS):
        level = tcm_level(score)
        month_cost.append(TCM_COST[level] + WEEKS_PER_MONTH * f * ACT_COST[k])
        score = score * (1.0 - rate)
        trajectory.append(score)

    return {
        "k": k,
        "f": f,
        "drop_rate": rate,
        "s_final": trajectory[-1],
        "s_reduction": s0 - trajectory[-1],
        "s_reduction_pct": (s0 - trajectory[-1]) / s0 if s0 > 0 else 0.0,
        "total_cost": float(sum(month_cost)),
        "trajectory": trajectory,
    }


def optimize_patient(row: pd.Series, freq_max: int = FREQ_MAX) -> tuple[dict, pd.DataFrame]:
    sample_id = int(row["sample_id"])
    s0 = float(row["s_tanshi"])
    age_group = int(row["age_group"])
    act_total = float(row["ACT_total"])

    candidates = []
    for k, f in feasible_actions(age_group, act_total, freq_max):
        result = simulate_plan(s0, k, f)
        result.update(
            {
                "sample_id": sample_id,
                "s0": s0,
                "age_group": age_group,
                "ACT_total": act_total,
                "feasible_budget": result["total_cost"] <= BUDGET,
            }
        )
        candidates.append(result)

    candidate_df = pd.DataFrame(candidates)
    feasible_df = candidate_df[candidate_df["feasible_budget"]].copy()
    if feasible_df.empty:
        chosen = candidate_df.sort_values("total_cost").iloc[0].to_dict()
    else:
        chosen = feasible_df.sort_values(["s_final", "total_cost"]).iloc[0].to_dict()
    return chosen, candidate_df


def pareto_front(patient_df: pd.DataFrame) -> pd.DataFrame:
    feasible_df = patient_df[patient_df["feasible_budget"]].copy().reset_index(drop=True)
    if feasible_df.empty:
        return feasible_df

    costs = feasible_df["total_cost"].to_numpy()
    finals = feasible_df["s_final"].to_numpy()
    dominated = np.zeros(len(feasible_df), dtype=bool)

    for i in range(len(feasible_df)):
        dominated[i] = np.any(
            (costs <= costs[i])
            & (finals <= finals[i])
            & ((costs < costs[i]) | (finals < finals[i]))
        )

    front = feasible_df.loc[~dominated].copy()
    return front.sort_values(["total_cost", "s_final"]).reset_index(drop=True)


def choose_balanced_plan(front: pd.DataFrame, ratio: float = BALANCED_RATIO) -> dict:
    optimal = front.sort_values(["s_final", "total_cost"]).iloc[0]
    target = float(optimal["s_reduction"]) * ratio
    balanced = front[front["s_reduction"] >= target].sort_values(["total_cost", "s_final"]).iloc[0].to_dict()
    balanced["optimal_k"] = int(optimal["k"])
    balanced["optimal_f"] = int(optimal["f"])
    balanced["optimal_cost"] = float(optimal["total_cost"])
    balanced["optimal_reduction_pct"] = float(optimal["s_reduction_pct"])
    balanced["cost_saving"] = float(optimal["total_cost"] - balanced["total_cost"])
    balanced["reduction_retention_ratio"] = (
        float(balanced["s_reduction"]) / float(optimal["s_reduction"])
        if float(optimal["s_reduction"]) > 0
        else 0.0
    )
    return balanced


def run_problem3_core(freq_max: int = FREQ_MAX) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | dict[int, int]]]:
    cfg = load_config()
    logger = setup_logger("appendix_q3")
    df = build_clean_dataset(cfg, logger)
    cohort = df[df["constitution_label"] == 5].copy().reset_index(drop=True)

    chosen_rows = []
    balanced_rows = []

    for _, row in cohort.iterrows():
        chosen, patient_df = optimize_patient(row, freq_max=freq_max)
        chosen_rows.append(chosen)
        front = pareto_front(patient_df)
        if not front.empty:
            balanced_rows.append(choose_balanced_plan(front))

    chosen_df = pd.DataFrame(chosen_rows)
    balanced_df = pd.DataFrame(balanced_rows)

    summary = {
        "n_patients": int(len(chosen_df)),
        "k_distribution": chosen_df["k"].value_counts().sort_index().to_dict(),
        "f_distribution": chosen_df["f"].value_counts().sort_index().to_dict(),
        "cost_mean": float(chosen_df["total_cost"].mean()),
        "cost_max": float(chosen_df["total_cost"].max()),
        "reduction_mean": float(chosen_df["s_reduction_pct"].mean()),
        "reduction_max": float(chosen_df["s_reduction_pct"].max()),
    }
    return chosen_df, balanced_df, summary


if __name__ == "__main__":
    chosen_df, balanced_df, summary_dict = run_problem3_core()
    print(summary_dict)
    print()
    print(chosen_df.head(10).to_string(index=False))
    print()
    print(balanced_df.head(10).to_string(index=False))
