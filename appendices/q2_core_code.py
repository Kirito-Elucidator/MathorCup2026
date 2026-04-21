from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess import BASE_COVARIATES, CONSTITUTION_SHORT, build_clean_dataset
from src.utils import load_config, setup_logger


EARLY_WARNING_FEATURES = [
    "s_tanshi",
    "ACT_total",
    "BMI",
    "uric_acid",
    "glucose",
    "age_group",
    "gender",
    "smoking",
    "drinking",
]


def stage1_high_risk(df: pd.DataFrame) -> pd.Series:
    abnormal_count = (
        (df["TC"] > 6.2).astype(int)
        + (df["TG"] > 1.7).astype(int)
        + (df["LDL_C"] > 3.1).astype(int)
        + (df["HDL_C"] < 1.04).astype(int)
    )
    comorbid = (abnormal_count >= 1) & (df["s_tanshi"] >= 60) & (df["ACT_total"] < 40)
    return (abnormal_count >= 3) | comorbid


def build_stage2_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    dummy_cols = [f"dummy_{name}" for name in CONSTITUTION_SHORT if name != "s_pinghe"]
    columns = EARLY_WARNING_FEATURES + dummy_cols
    X = df[columns].astype(float).copy()
    y = df["y_hyperlipid"].astype(int).copy()
    return X, y


def cv_auc_brier(X: pd.DataFrame, y: pd.Series, seed: int, folds: int = 5) -> dict[str, float]:
    continuous = [c for c in X.columns if not c.startswith("dummy_") and c not in BASE_COVARIATES]
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    auc_values, brier_values = [], []

    for train_idx, valid_idx in splitter.split(X, y):
        X_train = X.iloc[train_idx].copy()
        X_valid = X.iloc[valid_idx].copy()
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        scaler = StandardScaler().fit(X_train[continuous].values)
        X_train[continuous] = scaler.transform(X_train[continuous].values)
        X_valid[continuous] = scaler.transform(X_valid[continuous].values)

        model = sm.Logit(y_train, sm.add_constant(X_train)).fit(disp=False, method="bfgs", maxiter=200)
        prob = model.predict(sm.add_constant(X_valid))
        auc_values.append(roc_auc_score(y_valid, prob))
        brier_values.append(brier_score_loss(y_valid, prob))

    return {
        "auc_mean": float(np.mean(auc_values)),
        "auc_std": float(np.std(auc_values)),
        "brier_mean": float(np.mean(brier_values)),
        "brier_std": float(np.std(brier_values)),
    }


def two_stage_model(
    df: pd.DataFrame,
    seed: int = 42,
    folds: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | dict[str, float]]]:
    high_mask = stage1_high_risk(df).values
    X_all, y_all = build_stage2_matrix(df)

    X_stage2 = X_all.loc[~high_mask].reset_index(drop=True)
    y_stage2 = y_all.loc[~high_mask].reset_index(drop=True)
    continuous = [c for c in X_stage2.columns if not c.startswith("dummy_") and c not in BASE_COVARIATES]

    cv_result = cv_auc_brier(X_stage2, y_stage2, seed, folds)

    scaler = StandardScaler().fit(X_stage2[continuous].values)
    X_scaled = X_stage2.copy()
    X_scaled[continuous] = scaler.transform(X_stage2[continuous].values)
    model = sm.Logit(y_stage2, sm.add_constant(X_scaled)).fit(disp=False, method="bfgs", maxiter=200)
    prob_stage2 = model.predict(sm.add_constant(X_scaled)).values

    fpr, tpr, thresholds = roc_curve(y_stage2.values, prob_stage2)
    youden = tpr - fpr
    best_idx = int(np.argmax(youden))
    tau = float(thresholds[best_idx])

    levels = np.full(len(df), "低", dtype=object)
    levels[high_mask] = "高"
    levels[~high_mask] = np.where(prob_stage2 >= tau, "中", "低")

    prediction = df[
        ["sample_id", "s_tanshi", "ACT_total", "TC", "TG", "LDL_C", "HDL_C", "y_hyperlipid"]
    ].copy()
    prediction["stage1_high"] = high_mask
    prediction["stage2_prob"] = np.nan
    prediction.loc[~high_mask, "stage2_prob"] = prob_stage2
    prediction["risk_level"] = levels

    conf = np.exp(model.conf_int())
    coefficients = pd.DataFrame(
        {
            "feature": model.params.index,
            "beta": model.params.values,
            "p_value": model.pvalues.values,
            "OR": np.exp(model.params.values),
            "OR_low": conf[0].values,
            "OR_high": conf[1].values,
        }
    )

    counts = pd.Series(levels).value_counts().reindex(["低", "中", "高"]).fillna(0).astype(int)
    positive_rate = (
        prediction.groupby("risk_level")["y_hyperlipid"]
        .mean()
        .reindex(["低", "中", "高"])
        .fillna(0.0)
        .to_dict()
    )
    summary = {
        "stage1_n_high": int(high_mask.sum()),
        "stage1_positive_rate": float(df.loc[high_mask, "y_hyperlipid"].mean()),
        "stage2_tau": tau,
        "stage2_auc_insample": float(roc_auc_score(y_stage2, prob_stage2)),
        "stage2_cv": cv_result,
        "level_count": counts.to_dict(),
        "level_positive_rate": positive_rate,
    }
    return prediction, coefficients, summary


def run_problem2_core(seed: int = 42, folds: int = 5) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cfg = load_config()
    logger = setup_logger("appendix_q2")
    df = build_clean_dataset(cfg, logger)
    return two_stage_model(df, seed=seed, folds=folds)


if __name__ == "__main__":
    prediction_df, coef_df, summary_dict = run_problem2_core()
    print(summary_dict)
    print()
    print(coef_df.head(10).to_string(index=False))
    print()
    print(prediction_df.head(10).to_string(index=False))
