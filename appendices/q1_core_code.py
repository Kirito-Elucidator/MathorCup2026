from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LassoCV, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess import BLOOD_FEATURES, CONSTITUTION_SHORT, build_clean_dataset
from src.utils import load_config, setup_logger


FEATURES = BLOOD_FEATURES + ["ACT_total"]
CONSTITUTION_COVARIATES = ["age_group", "gender", "smoking", "drinking", "BMI"]
ZERO_TOL = 1e-8


def zscore(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    values = StandardScaler().fit_transform(df[cols].astype(float))
    return pd.DataFrame(values, columns=cols, index=df.index)


def spearman_table(df: pd.DataFrame, features: list[str], target: str) -> pd.DataFrame:
    rows = []
    for feature in features:
        rho, p_value = stats.spearmanr(df[feature], df[target])
        rows.append(
            {
                "feature": feature,
                "rho": float(rho),
                "p_value": float(p_value),
                "abs_rho": float(abs(rho)),
            }
        )
    return pd.DataFrame(rows).sort_values("abs_rho", ascending=False)


def standardized_logit(
    df: pd.DataFrame,
    features: list[str],
    target: str,
) -> tuple[sm.Logit, pd.DataFrame]:
    y = df[target].astype(int)
    X = sm.add_constant(zscore(df, features))
    model = sm.Logit(y, X).fit(disp=False, method="bfgs", maxiter=300)
    conf = np.exp(model.conf_int())
    result = pd.DataFrame(
        {
            "feature": model.params.index,
            "beta": model.params.values,
            "p_value": model.pvalues.values,
            "OR": np.exp(model.params.values),
            "OR_low": conf[0].values,
            "OR_high": conf[1].values,
        }
    )
    return model, result


def screen_tanshi(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    corr = spearman_table(df, FEATURES, "s_tanshi")
    Z = zscore(df, FEATURES)
    y = df["s_tanshi"].astype(float)

    lasso = LassoCV(cv=5, random_state=seed, n_alphas=100).fit(Z.values, y.values)
    lasso_df = pd.DataFrame(
        {
            "feature": FEATURES,
            "lasso_coef": lasso.coef_,
            "lasso_selected": np.abs(lasso.coef_) > ZERO_TOL,
        }
    )

    ols = sm.OLS(y, sm.add_constant(Z)).fit()
    ols_df = pd.DataFrame(
        {
            "feature": ["const"] + FEATURES,
            "ols_beta": ols.params.values,
            "ols_p": ols.pvalues.values,
        }
    )

    result = corr[["feature", "rho", "p_value"]].rename(columns={"p_value": "spearman_p"})
    result = result.merge(lasso_df, on="feature", how="left")
    result = result.merge(ols_df[ols_df["feature"] != "const"], on="feature", how="left")
    result["hit_count"] = (
        (result["spearman_p"] < 0.05).astype(int)
        + result["lasso_selected"].astype(int)
        + (result["ols_p"] < 0.05).astype(int)
    )
    return result.sort_values(["hit_count", "rho"], ascending=[False, False], key=lambda s: s.abs())


def screen_hyperlipid(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    corr = spearman_table(df, FEATURES, "y_hyperlipid")
    y = df["y_hyperlipid"].astype(int)
    Z = zscore(df, FEATURES)

    l1 = LogisticRegressionCV(
        Cs=20,
        cv=5,
        penalty="l1",
        solver="saga",
        max_iter=5000,
        random_state=seed,
        class_weight="balanced",
        scoring="roc_auc",
    ).fit(Z.values, y.values)
    l1_df = pd.DataFrame(
        {
            "feature": FEATURES,
            "l1_coef": l1.coef_[0],
            "l1_selected": np.abs(l1.coef_[0]) > ZERO_TOL,
        }
    )

    _, logit_df = standardized_logit(df, FEATURES, "y_hyperlipid")
    logit_df = logit_df[logit_df["feature"] != "const"]

    result = corr[["feature", "rho", "p_value"]].rename(columns={"p_value": "spearman_p"})
    result = result.merge(l1_df, on="feature", how="left")
    result = result.merge(logit_df[["feature", "OR", "OR_low", "OR_high", "p_value"]], on="feature", how="left")
    result = result.rename(columns={"p_value": "logit_p"})
    result["hit_count"] = (
        (result["spearman_p"] < 0.05).astype(int)
        + result["l1_selected"].astype(int)
        + (result["logit_p"] < 0.05).astype(int)
    )
    return result.sort_values(["hit_count", "rho"], ascending=[False, False], key=lambda s: s.abs())


def constitution_effect(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rates = (
        df.groupby("constitution_label", as_index=False)["y_hyperlipid"]
        .mean()
        .rename(columns={"y_hyperlipid": "positive_rate"})
        .sort_values("positive_rate", ascending=False)
    )

    dummy_cols = [f"dummy_{name}" for name in CONSTITUTION_SHORT if name != "s_pinghe"]
    X = sm.add_constant(df[dummy_cols + CONSTITUTION_COVARIATES].astype(float))
    y = df["y_hyperlipid"].astype(int)
    model = sm.Logit(y, X).fit(disp=False, method="bfgs", maxiter=300)
    conf = np.exp(model.conf_int())
    odds = pd.DataFrame(
        {
            "feature": model.params.index,
            "OR": np.exp(model.params.values),
            "OR_low": conf[0].values,
            "OR_high": conf[1].values,
            "p_value": model.pvalues.values,
        }
    )
    odds = odds[odds["feature"].str.startswith("dummy_")].sort_values("OR", ascending=False)
    return rates, odds


def run_problem1_core(seed: int = 42) -> dict[str, pd.DataFrame]:
    cfg = load_config()
    logger = setup_logger("appendix_q1")
    df = build_clean_dataset(cfg, logger)
    tanshi = screen_tanshi(df, seed)
    hyperlipid = screen_hyperlipid(df, seed)
    rates, odds = constitution_effect(df)
    return {
        "q1a": tanshi,
        "q1b": hyperlipid,
        "q1c_rate": rates,
        "q1c_or": odds,
    }


if __name__ == "__main__":
    results = run_problem1_core()
    print(results["q1a"].head(5).to_string(index=False))
    print()
    print(results["q1b"].head(5).to_string(index=False))
    print()
    print(results["q1c_rate"].to_string(index=False))
