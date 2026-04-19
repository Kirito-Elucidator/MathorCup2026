"""Problem 1:
  1A — screen indicators for 痰湿严重程度 (target = s_tanshi, continuous regression)
  1B — screen indicators for 高血脂风险 (target = y_hyperlipid, binary)
  1C — 9 体质 contribution (OR of constitution dummies vs hyperlipidemia)

Methodology per plan:
  · Spearman correlation + p-value
  · Standardised LassoCV (1A) / L1-Logistic CV (1B)
  · statsmodels OLS (1A) / Logistic (1B, 1C) with VIF and p-values
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LogisticRegressionCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .preprocess import ACTIVITY_FEATURES, BASE_COVARIATES, BLOOD_FEATURES, CONSTITUTION_SHORT, build_clean_dataset
from .utils import ROOT, ensure_dir, load_config, setup_logger, setup_matplotlib_zh


# Q1 主口径：活动量表只保留总分，避免 ACT=ADL+IADL 的机械共线性污染解释。
PRIMARY_CANDIDATE_FEATURES = BLOOD_FEATURES + ["ACT_total"]
SUPPLEMENTARY_ACTIVITY_FEATURES = ["ADL_total", "IADL_total"]
FULL_CANDIDATE_FEATURES = BLOOD_FEATURES + ACTIVITY_FEATURES
LIPID_DEFINITION_FEATURES = ["TC", "TG", "LDL_C", "HDL_C"]
WARNING_SENSITIVITY_FEATURES = [
    feature for feature in PRIMARY_CANDIDATE_FEATURES if feature not in LIPID_DEFINITION_FEATURES
]
COEF_ZERO_TOL = 1e-8


# ---------- helpers ----------

def spearman_table(df: pd.DataFrame, features: list[str], target: str) -> pd.DataFrame:
    rows = []
    for f in features:
        r, p = stats.spearmanr(df[f], df[target])
        rows.append({"feature": f, "rho": r, "p_value": p, "abs_rho": abs(r)})
    return pd.DataFrame(rows).sort_values("abs_rho", ascending=False)


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    Xc = sm.add_constant(X)
    rows = []
    for i, col in enumerate(Xc.columns):
        if col == "const":
            continue
        rows.append({"feature": col, "VIF": variance_inflation_factor(Xc.values, i)})
    return pd.DataFrame(rows)


def _zscore(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, StandardScaler]:
    scaler = StandardScaler()
    Z = scaler.fit_transform(df[cols].values)
    return pd.DataFrame(Z, columns=cols, index=df.index), scaler


def fit_standardized_logit_table(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    output_path: Path | None = None,
) -> tuple[sm.Logit, pd.DataFrame]:
    y = df[target].astype(int)
    Z, _ = _zscore(df, features)
    Xc = sm.add_constant(Z)
    model = sm.Logit(y, Xc).fit(disp=False, method="bfgs", maxiter=300)
    conf = np.exp(model.conf_int())
    out = pd.DataFrame({
        "feature": ["const"] + features,
        "beta": model.params.values,
        "p_value": model.pvalues.values,
        "OR": np.exp(model.params.values),
        "OR_low": conf[0].values,
        "OR_high": conf[1].values,
    })
    if output_path is not None:
        out.to_csv(output_path, index=False, encoding="utf-8-sig")
    return model, out


def plot_or_forest(
    plot_df: pd.DataFrame,
    label_col: str,
    fig_path: Path,
    title: str,
    xlabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, row in enumerate(plot_df.itertuples()):
        color = "#e45756" if row.p_value < 0.05 else "#bab0ac"
        ax.errorbar(row.OR, i,
                    xerr=[[max(0, row.OR - row.OR_low)], [max(0, row.OR_high - row.OR)]],
                    fmt="o", color=color, capsize=3)
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df[label_col])
    ax.axvline(1, color="k", lw=0.8, ls="--")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


# ---------- Supplementary checks (审稿意见改进) ----------

def rf_importance_for_tanshi(df: pd.DataFrame, tables_dir: Path, fig_dir: Path, seed: int) -> pd.DataFrame:
    """Non-linear sanity check: can a RandomForest predict s_tanshi from blood/activity?

    Reports **真 OOB R²** via `oob_score=True` + `rf.oob_score_`，并同时记录
    in-sample R² 作为过拟合参照。审稿修复：之前误把 `rf.score(X,y)` 标为 OOB。
    """
    features = PRIMARY_CANDIDATE_FEATURES.copy()
    X = df[features].values
    y = df["s_tanshi"].values
    rf = RandomForestRegressor(
        n_estimators=300, min_samples_leaf=10, random_state=seed,
        n_jobs=-1, oob_score=True,
    )
    rf.fit(X, y)
    oob_r2 = float(rf.oob_score_)
    train_r2 = float(rf.score(X, y))
    pi = permutation_importance(rf, X, y, n_repeats=20, random_state=seed, n_jobs=-1)
    out = pd.DataFrame({
        "feature": features,
        "impurity_importance": rf.feature_importances_,
        "permutation_importance_mean": pi.importances_mean,
        "permutation_importance_std": pi.importances_std,
        "rf_oob_r2": [oob_r2] * len(features),
        "rf_train_r2": [train_r2] * len(features),
    }).sort_values("permutation_importance_mean", ascending=False)
    out.to_csv(tables_dir / "q1a_rf_importance.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    plot_df = out.sort_values("permutation_importance_mean")
    ax.barh(plot_df["feature"], plot_df["permutation_importance_mean"],
            xerr=plot_df["permutation_importance_std"], color="#4c78a8")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(f"1A 补充 — 随机森林 permutation importance（OOB R²={oob_r2:.3f}，训练集 R²={train_r2:.3f}）")
    ax.set_xlabel("permutation importance (ΔR²)")
    fig.tight_layout()
    fig.savefig(fig_dir / "q1a_rf_importance.png", dpi=150)
    plt.close(fig)
    return out


def subset_spearman_tanshi(df: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    """Within-subset (痰湿体质 only) Spearman — stricter test for signal."""
    sub = df[df["constitution_label"] == 5].copy()
    rows = []
    for f in FULL_CANDIDATE_FEATURES:
        r, p = stats.spearmanr(sub[f], sub["s_tanshi"])
        rows.append({"feature": f, "rho_within_tanshi": r, "p_within_tanshi": p, "n": len(sub)})
    out = pd.DataFrame(rows).sort_values("rho_within_tanshi", key=np.abs, ascending=False)
    out.to_csv(tables_dir / "q1a_within_tanshi_spearman.csv", index=False, encoding="utf-8-sig")
    return out


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's δ 效应量：P(X>Y)−P(X<Y)。值域 [−1, 1]。"""
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return float("nan")
    # ranks-based O((n+m) log(n+m))
    xs = np.sort(x)
    # for each y value, count xs strictly greater / smaller
    gt = np.searchsorted(xs, y, side="right")  # count xs <= y
    lt = np.searchsorted(xs, y, side="left")   # count xs < y
    # xs > y = nx - gt ;  xs < y = lt ;  pair count nx*ny
    gt_total = int((nx - gt).sum())
    lt_total = int(lt.sum())
    return (gt_total - lt_total) / (nx * ny)


def profile_tanshi_cohort(df: pd.DataFrame, tables_dir: Path, fig_dir: Path) -> pd.DataFrame:
    """批 2：**画像指标** — 痰湿体质 (label=5) 人群 vs 其余 8 体质在血常规/活动/年龄/BMI
    上的差异（Welch t + Mann–Whitney U + Cliff's δ，BH-FDR 校正）。

    与上面的 `screen_tanshi_severity()` 的**连续预测**命题不同：这里回答"痰湿
    人群在临床指标上与非痰湿人群**整体上**是否不同"，是一个比"预测连续积分"
    更宽松、也更贴近临床描述的问法。
    """
    features = FULL_CANDIDATE_FEATURES + ["BMI", "age_group"]
    # BMI 已经在 FULL_CANDIDATE_FEATURES 里（blood features）—— 避免重复
    features = list(dict.fromkeys(features))
    tanshi_mask = df["constitution_label"] == 5
    rows = []
    for f in features:
        a = df.loc[tanshi_mask, f].to_numpy(dtype=float)
        b = df.loc[~tanshi_mask, f].to_numpy(dtype=float)
        t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
        u_stat, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")
        pooled_sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) +
                             (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        cohen_d = (a.mean() - b.mean()) / pooled_sd if pooled_sd > 0 else float("nan")
        delta = _cliffs_delta(a, b)
        rows.append({
            "feature": f,
            "n_tanshi": int(len(a)),
            "n_other": int(len(b)),
            "mean_tanshi": float(a.mean()),
            "mean_other": float(b.mean()),
            "median_tanshi": float(np.median(a)),
            "median_other": float(np.median(b)),
            "welch_t": float(t_stat),
            "welch_p": float(t_p),
            "mwu_p": float(u_p),
            "cohens_d": float(cohen_d),
            "cliffs_delta": float(delta),
        })
    out = pd.DataFrame(rows)
    # BH-FDR on the Welch p-values
    _, q_welch, *_ = multipletests(out["welch_p"].values, method="fdr_bh")
    _, q_mwu, *_ = multipletests(out["mwu_p"].values, method="fdr_bh")
    out["welch_q_bh"] = q_welch
    out["mwu_q_bh"] = q_mwu
    out["sig_welch_q05"] = out["welch_q_bh"] < 0.05
    out["sig_mwu_q05"] = out["mwu_q_bh"] < 0.05
    out = out.sort_values("cliffs_delta", key=lambda s: s.abs(), ascending=False)
    out.to_csv(tables_dir / "q1a_tanshi_profile.csv", index=False, encoding="utf-8-sig")

    # Plot: effect-size (Cliff's δ) bar with q<0.05 colored red
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_df = out.sort_values("cliffs_delta")
    colors = ["#e45756" if s else "#bab0ac" for s in plot_df["sig_welch_q05"]]
    ax.barh(plot_df["feature"], plot_df["cliffs_delta"], color=colors)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Cliff's δ  (痰湿 − 非痰湿，正 = 痰湿更高)")
    ax.set_title("批 2 — 痰湿 vs 非痰湿画像差异（红色 BH-FDR q<0.05）")
    fig.tight_layout()
    fig.savefig(fig_dir / "q1a_tanshi_profile.png", dpi=150)
    plt.close(fig)
    return out


def summarize_tanshi_auxiliary_indicators(
    corr: pd.DataFrame,
    lasso_df: pd.DataFrame,
    ols_df: pd.DataFrame,
    rf_imp: pd.DataFrame,
    within_df: pd.DataFrame,
    profile_df: pd.DataFrame,
    tables_dir: Path,
) -> pd.DataFrame:
    """Build a deterministic auxiliary-indicator ranking for the paper write-up.

    This does not claim statistical significance. It provides a transparent
    ordering of which blood/activity variables carry relatively more
    information for observing痰湿严重度 when no stable proxy survives the
    strict screening chain.
    """
    features = PRIMARY_CANDIDATE_FEATURES.copy()
    ols_use = ols_df[ols_df["feature"].isin(features)].copy()
    within_use = within_df[within_df["feature"].isin(features)].copy()
    profile_use = profile_df[profile_df["feature"].isin(features)].copy()

    out = corr[corr["feature"].isin(features)][["feature", "rho", "abs_rho", "p_value"]].rename(
        columns={"p_value": "spearman_p"}
    )
    out = out.merge(lasso_df[["feature", "lasso_coef", "lasso_abs"]], on="feature", how="left")
    out = out.merge(
        ols_use[["feature", "beta", "p_value"]].rename(columns={"beta": "ols_beta_std", "p_value": "ols_p"}),
        on="feature",
        how="left",
    )
    out = out.merge(
        rf_imp[["feature", "permutation_importance_mean", "permutation_importance_std"]],
        on="feature",
        how="left",
    )
    out = out.merge(
        within_use[["feature", "rho_within_tanshi", "p_within_tanshi"]],
        on="feature",
        how="left",
    )
    out = out.merge(
        profile_use[["feature", "cliffs_delta", "welch_q_bh", "mean_tanshi", "mean_other"]],
        on="feature",
        how="left",
    )
    out["abs_ols_beta_std"] = out["ols_beta_std"].abs()
    out["abs_rho_within_tanshi"] = out["rho_within_tanshi"].abs()
    out["abs_cliffs_delta"] = out["cliffs_delta"].abs()

    rank_cols = [
        "abs_rho",
        "lasso_abs",
        "abs_ols_beta_std",
        "permutation_importance_mean",
        "abs_rho_within_tanshi",
        "abs_cliffs_delta",
    ]
    for col in rank_cols:
        out[f"{col}_rank"] = out[col].rank(ascending=False, method="average")
    out["composite_rank_mean"] = out[[f"{col}_rank" for col in rank_cols]].mean(axis=1)
    out["auxiliary_indicator"] = out["composite_rank_mean"].rank(method="first") <= 4
    out = out.sort_values(["auxiliary_indicator", "composite_rank_mean"], ascending=[False, True])
    out.to_csv(tables_dir / "q1a_auxiliary_indicators.csv", index=False, encoding="utf-8-sig")
    return out


def logit_cv_auc(X: pd.DataFrame, y: pd.Series, seed: int, k: int = 5) -> dict:
    """Out-of-sample CV AUC + Brier for the Q1B statsmodels-style logistic on full candidate set."""
    features = list(X.columns)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    aucs, briers = [], []
    for tr, va in skf.split(X, y):
        X_tr = X.iloc[tr].copy()
        X_va = X.iloc[va].copy()
        y_tr, y_va = y.iloc[tr], y.iloc[va]
        scaler = StandardScaler().fit(X_tr.values)
        X_tr_s = scaler.transform(X_tr.values)
        X_va_s = scaler.transform(X_va.values)
        Xc_tr = sm.add_constant(pd.DataFrame(X_tr_s, columns=features, index=X_tr.index))
        Xc_va = sm.add_constant(pd.DataFrame(X_va_s, columns=features, index=X_va.index))
        m = sm.Logit(y_tr, Xc_tr).fit(disp=False, method="bfgs", maxiter=200)
        p = m.predict(Xc_va)
        aucs.append(roc_auc_score(y_va, p))
        briers.append(brier_score_loss(y_va, p))
    return {"cv_auc_mean": float(np.mean(aucs)), "cv_auc_std": float(np.std(aucs)),
            "cv_brier_mean": float(np.mean(briers)), "cv_brier_std": float(np.std(briers)),
            "folds": k}


def joint_wald_constitution(
    df: pd.DataFrame,
    tables_dir: Path,
    covariates: list[str],
    output_name: str,
) -> dict:
    """对二分类 y_hyperlipid Logistic 中 8 个体质哑变量做整体 Wald 检验。"""
    dummy_cols = [f"dummy_{name}" for name in CONSTITUTION_SHORT if name != "s_pinghe"]
    X = df[dummy_cols + covariates].astype(float)
    y = df["y_hyperlipid"].astype(int)
    Xc = sm.add_constant(X)
    logit = sm.Logit(y, Xc).fit(disp=False, method="bfgs", maxiter=300)
    param_names = list(Xc.columns)
    R = np.zeros((len(dummy_cols), len(param_names)))
    for i, name in enumerate(dummy_cols):
        R[i, param_names.index(name)] = 1.0
    wald = logit.wald_test(R, use_f=False, scalar=True)
    out = {
        "statistic": float(wald.statistic),
        "p_value": float(wald.pvalue),
        "df": int(R.shape[0]),
        "dummies_tested": dummy_cols,
        "covariates": covariates,
        "null_hypothesis": "all 8 non-reference constitution dummies jointly zero",
    }
    (tables_dir / output_name).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def fit_constitution_dummy_model(
    df: pd.DataFrame,
    tables_dir: Path,
    fig_dir: Path,
    covariates: list[str],
    output_name: str,
    fig_name: str,
    title: str,
) -> pd.DataFrame:
    dummy_cols = [f"dummy_{name}" for name in CONSTITUTION_SHORT if name != "s_pinghe"]
    cn_map = {
        "s_pinghe": "平和质",
        "s_qixu": "气虚质",
        "s_yangxu": "阳虚质",
        "s_yinxu": "阴虚质",
        "s_tanshi": "痰湿质",
        "s_shire": "湿热质",
        "s_xueyu": "血瘀质",
        "s_qiyu": "气郁质",
        "s_teping": "特禀质",
    }
    X = df[dummy_cols + covariates].astype(float)
    y = df["y_hyperlipid"].astype(int)
    Xc = sm.add_constant(X)
    logit = sm.Logit(y, Xc).fit(disp=False, method="bfgs", maxiter=300)
    conf = np.exp(logit.conf_int())
    or_df = pd.DataFrame({
        "feature": logit.params.index,
        "beta": logit.params.values,
        "p_value": logit.pvalues.values,
        "OR": np.exp(logit.params.values),
        "OR_low": conf[0].values,
        "OR_high": conf[1].values,
        "model_covariates": [",".join(covariates)] * len(logit.params.index),
    })
    or_df.to_csv(tables_dir / output_name, index=False, encoding="utf-8-sig")

    c_df = or_df[or_df["feature"].str.startswith("dummy_")].copy()
    c_df["constitution"] = c_df["feature"].str.replace("dummy_", "", regex=False).map(cn_map)
    c_df = c_df.sort_values("OR")
    plot_or_forest(
        c_df,
        label_col="constitution",
        fig_path=fig_dir / fig_name,
        title=title,
        xlabel="OR (95% CI) — 以平和质为参考",
    )
    return or_df


def multinomial_by_constitution(df: pd.DataFrame, tables_dir: Path, fig_dir: Path) -> pd.DataFrame:
    """批 3 · 第二半：**多项 Logistic**，y_type ∈ {0=阴性, 1=高 TC, 2=高 TG, 3=混合}，
    8 体质哑变量（ref=平和质）+ 协变量（年龄、性别、烟、酒、BMI）；**不含 TC/TG**
    以免把目标构造一路抵消掉。

    每个 (体质, 分型) 给出 OR + 95% CI + p_value，BH-FDR 校正。
    """
    dummy_cols = [f"dummy_{name}" for name in CONSTITUTION_SHORT if name != "s_pinghe"]
    covariates = ["age_group", "gender", "smoking", "drinking", "BMI", "ACT_total"]
    X = df[dummy_cols + covariates].astype(float)
    y = df["y_type"].astype(int)
    Xc = sm.add_constant(X)
    mn = sm.MNLogit(y, Xc).fit(disp=False, method="bfgs", maxiter=400)

    cn_map = {"s_pinghe": "平和质", "s_qixu": "气虚质", "s_yangxu": "阳虚质",
              "s_yinxu": "阴虚质", "s_tanshi": "痰湿质", "s_shire": "湿热质",
              "s_xueyu": "血瘀质", "s_qiyu": "气郁质", "s_teping": "特禀质"}
    ytype_label = {1: "高TC", 2: "高TG", 3: "混合"}

    # mn.params: shape (n_features, n_classes-1)；列对应 y_type = 1, 2, 3 vs 0
    params = mn.params
    pvalues = mn.pvalues
    conf = mn.conf_int()
    # conf from statsmodels MNLogit has MultiIndex rows (class, feature)
    rows = []
    for class_idx in range(params.shape[1]):
        cls = sorted(df["y_type"].unique())[class_idx + 1]  # skip baseline 0
        for feat in dummy_cols:
            beta = params.iloc[:, class_idx].loc[feat]
            p = pvalues.iloc[:, class_idx].loc[feat]
            try:
                ci = conf.loc[(cls, feat)]
            except KeyError:
                ci = conf.xs(feat, level=1).iloc[class_idx]
            lo, hi = float(ci.iloc[0]), float(ci.iloc[1])
            rows.append({
                "y_type": cls,
                "y_type_label": ytype_label[cls],
                "constitution": cn_map[feat.replace("dummy_", "")],
                "feature": feat,
                "beta": float(beta),
                "p_value": float(p),
                "OR": float(np.exp(beta)),
                "OR_low": float(np.exp(lo)),
                "OR_high": float(np.exp(hi)),
            })
    out = pd.DataFrame(rows)
    _, q, *_ = multipletests(out["p_value"].values, method="fdr_bh")
    out["p_fdr_bh"] = q
    out["sig_q05"] = out["p_fdr_bh"] < 0.05
    out = out.sort_values(["y_type", "OR"], ascending=[True, True])
    out.to_csv(tables_dir / "q1c_multinomial_or.csv", index=False, encoding="utf-8-sig")

    # forest plot: 3 subplots (class 1/2/3), horizontal OR per constitution
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for ax, (cls, lbl) in zip(axes, ytype_label.items()):
        sub = out[out["y_type"] == cls].copy().sort_values("OR")
        for i, row in enumerate(sub.itertuples()):
            color = "#e45756" if row.sig_q05 else "#bab0ac"
            ax.errorbar(row.OR, i,
                        xerr=[[max(0, row.OR - row.OR_low)],
                              [max(0, row.OR_high - row.OR)]],
                        fmt="o", color=color, capsize=3)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(sub["constitution"])
        ax.axvline(1, color="k", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("OR (95% CI, log scale)")
        ax.set_title(f"y_type={cls} ({lbl}) vs 阴性")
    fig.suptitle("批 3 — 多项分型 × 9 体质 OR 森林图（红色 BH-FDR q<0.05）")
    fig.tight_layout()
    fig.savefig(fig_dir / "q1c_multinomial_or_forest.png", dpi=150)
    plt.close(fig)
    return out


def constitution_continuous_model(
    df: pd.DataFrame,
    tables_dir: Path,
    fig_dir: Path,
    covariates: list[str],
    output_name: str,
    fig_name: str,
    title: str,
    interactions: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Use 9 continuous constitution scores with optional interactions + BH-FDR."""
    score_cols = CONSTITUTION_SHORT.copy()
    cn_map = {
        "s_pinghe": "平和质",
        "s_qixu": "气虚质",
        "s_yangxu": "阳虚质",
        "s_yinxu": "阴虚质",
        "s_tanshi": "痰湿质",
        "s_shire": "湿热质",
        "s_xueyu": "血瘀质",
        "s_qiyu": "气郁质",
        "s_teping": "特禀质",
    }
    Z = pd.DataFrame(StandardScaler().fit_transform(df[score_cols].values), columns=score_cols, index=df.index)
    X = pd.concat([Z, df[covariates].astype(float)], axis=1)
    interaction_names: list[str] = []
    for left, right in interactions or []:
        name = f"int_{left}_{right}"
        X[name] = Z[left].values * df[right].values
        interaction_names.append(name)
    y = df["y_hyperlipid"].astype(int)
    Xc = sm.add_constant(X)
    model = sm.Logit(y, Xc).fit(disp=False, method="bfgs", maxiter=300)
    conf = np.exp(model.conf_int())
    out = pd.DataFrame({
        "feature": model.params.index,
        "beta": model.params.values,
        "p_value": model.pvalues.values,
        "OR": np.exp(model.params.values),
        "OR_low": conf[0].values,
        "OR_high": conf[1].values,
        "model_covariates": [",".join(covariates)] * len(model.params.index),
        "interactions": [",".join(interaction_names)] * len(model.params.index),
    })
    mask = out["feature"].isin(score_cols)
    _, q, *_ = multipletests(out.loc[mask, "p_value"].values, method="fdr_bh")
    out["p_fdr_bh"] = np.nan
    out.loc[mask, "p_fdr_bh"] = q
    out.to_csv(tables_dir / output_name, index=False, encoding="utf-8-sig")

    c_df = out[out["feature"].isin(score_cols)].copy()
    c_df["name"] = c_df["feature"].map(cn_map)
    c_df = c_df.sort_values("OR")
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, row in enumerate(c_df.itertuples()):
        is_sig = row.p_fdr_bh < 0.05 if not np.isnan(row.p_fdr_bh) else False
        color = "#e45756" if is_sig else "#bab0ac"
        ax.errorbar(row.OR, i,
                    xerr=[[max(0, row.OR - row.OR_low)], [max(0, row.OR_high - row.OR)]],
                    fmt="o", color=color, capsize=3)
    ax.set_yticks(range(len(c_df)))
    ax.set_yticklabels(c_df["name"])
    ax.axvline(1, color="k", lw=0.8, ls="--")
    ax.set_xlabel("OR per 1σ 分数增加 (已控制协变量)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(fig_dir / fig_name, dpi=150)
    plt.close(fig)
    return out


# ---------- 1A: 痰湿严重程度 ----------

def screen_tanshi_severity(df: pd.DataFrame, tables_dir: Path, fig_dir: Path, seed: int) -> dict:
    target = "s_tanshi"
    # 主口径：血常规 + 活动总分 ACT，避免把 ADL/IADL/ACT 机械恒等式直接带入主模型。
    features = PRIMARY_CANDIDATE_FEATURES.copy()

    corr = spearman_table(df, features, target)
    corr.to_csv(tables_dir / "q1a_spearman_tanshi.csv", index=False, encoding="utf-8-sig")

    X = df[features].copy()
    y = df[target].astype(float)
    vif = vif_table(X)
    vif.to_csv(tables_dir / "q1a_vif.csv", index=False, encoding="utf-8-sig")

    # LASSO on standardised features
    Z, _ = _zscore(df, features)
    lasso = LassoCV(cv=5, random_state=seed, n_alphas=100).fit(Z.values, y.values)
    lasso_df = pd.DataFrame({
        "feature": features,
        "lasso_coef": lasso.coef_,
        "lasso_abs": np.abs(lasso.coef_),
        "selected": np.abs(lasso.coef_) > COEF_ZERO_TOL,
    }).sort_values("lasso_abs", ascending=False)
    lasso_df.to_csv(tables_dir / "q1a_lasso.csv", index=False, encoding="utf-8-sig")

    # OLS with all candidates (for p-values & standardized betas)
    # use standardised X so coefficients are comparable
    Xc = sm.add_constant(Z)
    ols_model = sm.OLS(y, Xc).fit()
    ols_df = pd.DataFrame({
        "feature": ["const"] + features,
        "beta": ols_model.params.values,
        "std_err": ols_model.bse.values,
        "t": ols_model.tvalues.values,
        "p_value": ols_model.pvalues.values,
    })
    ols_df.to_csv(tables_dir / "q1a_ols.csv", index=False, encoding="utf-8-sig")

    # Final key indicator list
    spearman_hit = set(corr.loc[(corr["p_value"] < 0.05) & (corr["abs_rho"] >= 0.15), "feature"])
    lasso_hit = set(lasso_df.loc[lasso_df["selected"], "feature"])
    ols_hit = set(ols_df.loc[ols_df["p_value"] < 0.05, "feature"]) - {"const"}

    key = pd.DataFrame({"feature": features})
    key["spearman_hit"] = key["feature"].isin(spearman_hit)
    key["lasso_hit"] = key["feature"].isin(lasso_hit)
    key["ols_hit"] = key["feature"].isin(ols_hit)
    key["hit_count"] = key[["spearman_hit", "lasso_hit", "ols_hit"]].sum(axis=1)
    key["selected_union"] = key["hit_count"] >= 1
    key["selected_majority"] = key["hit_count"] >= 2
    # merge extra info
    key = key.merge(corr[["feature", "rho", "p_value"]].rename(columns={"p_value": "spearman_p"}),
                    on="feature", how="left")
    key = key.merge(lasso_df[["feature", "lasso_coef"]], on="feature", how="left")
    key = key.merge(ols_df[["feature", "beta", "p_value"]].rename(columns={"beta": "ols_beta_std",
                                                                            "p_value": "ols_p"}),
                    on="feature", how="left")
    key = key.sort_values(["hit_count", "abs_rho" if "abs_rho" in key.columns else "hit_count"],
                          ascending=[False, False], key=lambda s: s.abs() if s.name == "abs_rho" else s)
    key.to_csv(tables_dir / "q1a_key_features.csv", index=False, encoding="utf-8-sig")

    # Plot: coef bar (standardised OLS)
    plot_df = ols_df[ols_df["feature"] != "const"].copy()
    plot_df = plot_df.sort_values("beta")
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#e45756" if p < 0.05 else "#bab0ac" for p in plot_df["p_value"]]
    ax.barh(plot_df["feature"], plot_df["beta"], color=colors)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title("1A — 痰湿积分 OLS 标准化系数（红色 p<0.05）")
    ax.set_xlabel("标准化 β")
    fig.tight_layout()
    fig.savefig(fig_dir / "q1a_ols_coef.png", dpi=150)
    plt.close(fig)

    return {"corr": corr, "lasso": lasso_df, "ols": ols_df, "key": key,
            "r_squared": float(ols_model.rsquared),
            "lasso_alpha": float(lasso.alpha_)}


# ---------- 1B: 高血脂风险 ----------

def screen_hyperlipid_risk(df: pd.DataFrame, tables_dir: Path, fig_dir: Path, seed: int) -> dict:
    target = "y_hyperlipid"
    features = PRIMARY_CANDIDATE_FEATURES.copy()

    corr = spearman_table(df, features, target)
    corr.to_csv(tables_dir / "q1b_spearman_hyperlipid.csv", index=False, encoding="utf-8-sig")

    y = df[target].astype(int)

    Z, _ = _zscore(df, features)
    # L1 logistic with CV
    l1_logit = LogisticRegressionCV(
        Cs=20, cv=5, penalty="l1", solver="saga", max_iter=5000,
        random_state=seed, class_weight="balanced", scoring="roc_auc",
    ).fit(Z.values, y.values)
    l1_df = pd.DataFrame({
        "feature": features,
        "l1_logit_coef": l1_logit.coef_[0],
        "l1_logit_abs": np.abs(l1_logit.coef_[0]),
        "selected": np.abs(l1_logit.coef_[0]) > COEF_ZERO_TOL,
    }).sort_values("l1_logit_abs", ascending=False)
    l1_df.to_csv(tables_dir / "q1b_l1_logit.csv", index=False, encoding="utf-8-sig")

    # statsmodels logit with covariates for p-values & OR
    logit_model, sm_df = fit_standardized_logit_table(
        df,
        features,
        target,
        output_path=tables_dir / "q1b_logit.csv",
    )

    # Key features
    spearman_hit = set(corr.loc[(corr["p_value"] < 0.05) & (corr["abs_rho"] >= 0.1), "feature"])
    l1_hit = set(l1_df.loc[l1_df["selected"], "feature"])
    sm_hit = set(sm_df.loc[sm_df["p_value"] < 0.05, "feature"]) - {"const"}

    key = pd.DataFrame({"feature": features})
    key["spearman_hit"] = key["feature"].isin(spearman_hit)
    key["l1_logit_hit"] = key["feature"].isin(l1_hit)
    key["logit_hit"] = key["feature"].isin(sm_hit)
    key["hit_count"] = key[["spearman_hit", "l1_logit_hit", "logit_hit"]].sum(axis=1)
    key["selected_union"] = key["hit_count"] >= 1
    key["selected_majority"] = key["hit_count"] >= 2
    key = key.merge(corr[["feature", "rho", "p_value"]].rename(columns={"p_value": "spearman_p"}),
                    on="feature", how="left")
    key = key.merge(l1_df[["feature", "l1_logit_coef"]], on="feature", how="left")
    key = key.merge(sm_df[["feature", "OR", "OR_low", "OR_high", "p_value"]]
                    .rename(columns={"p_value": "logit_p"}),
                    on="feature", how="left")
    key = key.sort_values("hit_count", ascending=False)
    key.to_csv(tables_dir / "q1b_key_features.csv", index=False, encoding="utf-8-sig")

    plot_df = sm_df[sm_df["feature"] != "const"].copy().sort_values("OR")
    plot_or_forest(
        plot_df,
        label_col="feature",
        fig_path=fig_dir / "q1b_or_forest.png",
        title="1B — 特征 → 高血脂 OR 森林图（标准化；红色 p<0.05）",
        xlabel="OR (95% CI)",
    )

    return {"corr": corr, "l1": l1_df, "logit": sm_df, "key": key,
            "pseudo_r2": float(logit_model.prsquared)}


def screen_hyperlipid_warning_sensitivity(df: pd.DataFrame, tables_dir: Path, fig_dir: Path, seed: int) -> dict:
    """Sensitivity check: remove the lipid-definition variables and test residual warning ability."""
    target = "y_hyperlipid"
    features = WARNING_SENSITIVITY_FEATURES.copy()
    corr = spearman_table(df, features, target)
    corr.to_csv(tables_dir / "q1b_warning_sensitivity_spearman.csv", index=False, encoding="utf-8-sig")
    model, coef_df = fit_standardized_logit_table(
        df,
        features,
        target,
        output_path=tables_dir / "q1b_warning_sensitivity.csv",
    )
    metrics = logit_cv_auc(df[features].astype(float), df[target].astype(int), seed)
    metrics["features"] = features
    metrics["note"] = "Removed TC/TG/LDL_C/HDL_C to separate screening from definition-rule restatement."
    (tables_dir / "q1b_warning_sensitivity_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_df = coef_df[coef_df["feature"] != "const"].copy().sort_values("OR")
    plot_or_forest(
        plot_df,
        label_col="feature",
        fig_path=fig_dir / "q1b_warning_sensitivity_or.png",
        title="1B 敏感性 — 剔除定义式脂质变量后的 OR",
        xlabel="OR (95% CI)",
    )
    return {"corr": corr, "logit": coef_df, "metrics": metrics, "pseudo_r2": float(model.prsquared)}


def summarize_shared_q1_features(
    q1a_key: pd.DataFrame,
    q1b_key: pd.DataFrame,
    tables_dir: Path,
) -> pd.DataFrame:
    out = q1a_key[["feature", "hit_count", "selected_majority", "rho", "spearman_p", "lasso_coef", "ols_beta_std", "ols_p"]]
    out = out.rename(columns={
        "hit_count": "q1a_hit_count",
        "selected_majority": "q1a_selected_majority",
        "rho": "q1a_rho",
        "spearman_p": "q1a_spearman_p",
        "lasso_coef": "q1a_lasso_coef",
        "ols_beta_std": "q1a_ols_beta_std",
        "ols_p": "q1a_ols_p",
    })
    out = out.merge(
        q1b_key[["feature", "hit_count", "selected_majority", "rho", "spearman_p", "l1_logit_coef", "OR", "OR_low", "OR_high", "logit_p"]],
        on="feature",
        how="outer",
    ).rename(columns={
        "hit_count": "q1b_hit_count",
        "selected_majority": "q1b_selected_majority",
        "rho": "q1b_rho",
        "spearman_p": "q1b_spearman_p",
        "l1_logit_coef": "q1b_l1_logit_coef",
        "OR": "q1b_OR",
        "OR_low": "q1b_OR_low",
        "OR_high": "q1b_OR_high",
        "logit_p": "q1b_logit_p",
    })
    out["q1a_selected_majority"] = out["q1a_selected_majority"].fillna(False)
    out["q1b_selected_majority"] = out["q1b_selected_majority"].fillna(False)
    out["shared_feature"] = out["q1a_selected_majority"] & out["q1b_selected_majority"]
    out = out.sort_values(["shared_feature", "q1b_hit_count", "q1a_hit_count"], ascending=[False, False, False])
    out.to_csv(tables_dir / "q1ab_shared_features.csv", index=False, encoding="utf-8-sig")
    return out


# ---------- 1C: 九体质贡献度 ----------

def constitution_contribution(df: pd.DataFrame, tables_dir: Path, fig_dir: Path, seed: int) -> dict:
    # crude rate
    label_to_cn = {1: "平和质", 2: "气虚质", 3: "阳虚质", 4: "阴虚质",
                   5: "痰湿质", 6: "湿热质", 7: "血瘀质", 8: "气郁质", 9: "特禀质"}
    rate = df.groupby("constitution_label")["y_hyperlipid"].agg(["count", "sum", "mean"]).reset_index()
    rate.columns = ["constitution_label", "n", "n_pos", "rate"]
    rate["constitution"] = rate["constitution_label"].map(label_to_cn)

    # chi-square test
    ct = pd.crosstab(df["constitution_label"], df["y_hyperlipid"])
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct.values)
    rate.to_csv(tables_dir / "q1c_crude_rate.csv", index=False, encoding="utf-8-sig")

    primary_covariates = BASE_COVARIATES + ["BMI", "ACT_total"]
    sensitivity_covariates = BASE_COVARIATES + ["BMI", "TC", "TG"]
    or_primary = fit_constitution_dummy_model(
        df,
        tables_dir,
        fig_dir,
        covariates=primary_covariates,
        output_name="q1c_adjusted_primary.csv",
        fig_name="q1c_constitution_or.png",
        title="1C 主口径 — 9 种体质对高血脂发病风险的 OR（不含定义式脂质变量）",
    )
    # Keep legacy filename mapped to the primary adjusted result.
    or_primary.to_csv(tables_dir / "q1c_constitution_logit.csv", index=False, encoding="utf-8-sig")
    or_sensitivity = fit_constitution_dummy_model(
        df,
        tables_dir,
        fig_dir,
        covariates=sensitivity_covariates,
        output_name="q1c_adjusted_sensitivity.csv",
        fig_name="q1c_constitution_or_sensitivity.png",
        title="1C 敏感性 — 加入血脂定义变量后的体质 OR",
    )

    return {
        "crude": rate,
        "chi2": chi2,
        "p_chi": p_chi,
        "primary": or_primary,
        "sensitivity": or_sensitivity,
        "primary_covariates": primary_covariates,
        "sensitivity_covariates": sensitivity_covariates,
    }


def main() -> None:
    cfg = load_config()
    setup_matplotlib_zh(cfg.get("fonts", []))
    logger = setup_logger("q1", Path(cfg["paths"]["logs_dir"]) / "q1.log")
    tables_dir = ensure_dir(cfg["paths"]["tables_dir"])
    fig_dir = ensure_dir(cfg["paths"]["figures_dir"])
    seed = cfg["analysis"]["random_seed"]

    df = build_clean_dataset(cfg, logger)
    logger.info("Running 1A …")
    res_a = screen_tanshi_severity(df, tables_dir, fig_dir, seed)
    logger.info("1A OLS R²=%.3f, LASSO α=%.4f; selected=%s",
                res_a["r_squared"], res_a["lasso_alpha"],
                res_a["key"].loc[res_a["key"]["selected_majority"], "feature"].tolist())

    logger.info("Running 1A+ 非线性 & 痰湿子集补强 …")
    rf_imp = rf_importance_for_tanshi(df, tables_dir, fig_dir, seed)
    logger.info("1A+ RF perm importance top-3:\n%s", rf_imp.head(3).to_string(index=False))
    sub_sp = subset_spearman_tanshi(df, tables_dir)
    logger.info("1A+ within-痰湿 Spearman top-3:\n%s", sub_sp.head(3).to_string(index=False))

    # 批 2 — 痰湿 vs 非痰湿 画像差异
    profile_df = profile_tanshi_cohort(df, tables_dir, fig_dir)
    sig_n = int(profile_df["sig_welch_q05"].sum())
    logger.info("批2 痰湿画像：%d / %d 特征 BH-FDR q<0.05。top-5 |Cliff's δ|:\n%s",
                sig_n, len(profile_df),
                profile_df.head(5)[["feature", "mean_tanshi", "mean_other",
                                     "cliffs_delta", "cohens_d", "welch_q_bh"]]
                .to_string(index=False))
    aux_df = summarize_tanshi_auxiliary_indicators(
        res_a["corr"], res_a["lasso"], res_a["ols"], rf_imp, sub_sp, profile_df, tables_dir
    )
    logger.info("1A auxiliary indicators=%s",
                aux_df.loc[aux_df["auxiliary_indicator"], "feature"].tolist())

    logger.info("Running 1B …")
    res_b = screen_hyperlipid_risk(df, tables_dir, fig_dir, seed)
    logger.info("1B Pseudo R²=%.3f; selected=%s",
                res_b["pseudo_r2"],
                res_b["key"].loc[res_b["key"]["selected_majority"], "feature"].tolist())
    shared_df = summarize_shared_q1_features(res_a["key"], res_b["key"], tables_dir)
    logger.info("Q1AB shared features=%s",
                shared_df.loc[shared_df["shared_feature"], "feature"].tolist())
    logger.info("Running 1B+ CV AUC/Brier …")
    cv_metrics = logit_cv_auc(df[PRIMARY_CANDIDATE_FEATURES].astype(float),
                              df["y_hyperlipid"].astype(int), seed)
    logger.info("1B+ 5-fold CV: AUC=%.3f±%.3f, Brier=%.3f±%.3f",
                cv_metrics["cv_auc_mean"], cv_metrics["cv_auc_std"],
                cv_metrics["cv_brier_mean"], cv_metrics["cv_brier_std"])
    (tables_dir / "q1b_cv_metrics.json").write_text(
        json.dumps(cv_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Running 1B sensitivity (remove lipid-definition features) …")
    res_b_sens = screen_hyperlipid_warning_sensitivity(df, tables_dir, fig_dir, seed)
    logger.info("1B sensitivity CV: AUC=%.3f±%.3f, Brier=%.3f±%.3f",
                res_b_sens["metrics"]["cv_auc_mean"], res_b_sens["metrics"]["cv_auc_std"],
                res_b_sens["metrics"]["cv_brier_mean"], res_b_sens["metrics"]["cv_brier_std"])

    logger.info("Running 1C …")
    res_c = constitution_contribution(df, tables_dir, fig_dir, seed)
    logger.info("1C chi2=%.2f, p=%.4g", res_c["chi2"], res_c["p_chi"])
    # 批 3 — 联合 Wald + 多项分型
    wald_primary = joint_wald_constitution(
        df,
        tables_dir,
        covariates=res_c["primary_covariates"],
        output_name="q1c_joint_wald_primary.json",
    )
    # Keep the legacy filename pointing at the primary adjusted result.
    (tables_dir / "q1c_joint_wald.json").write_text(
        json.dumps(wald_primary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    wald_sensitivity = joint_wald_constitution(
        df,
        tables_dir,
        covariates=res_c["sensitivity_covariates"],
        output_name="q1c_joint_wald_sensitivity.json",
    )
    logger.info("批3 联合 Wald（主口径）: χ²=%.3f, df=%d, p=%.4g",
                wald_primary["statistic"], wald_primary["df"], wald_primary["p_value"])
    logger.info("批3 联合 Wald（敏感性）: χ²=%.3f, df=%d, p=%.4g",
                wald_sensitivity["statistic"], wald_sensitivity["df"], wald_sensitivity["p_value"])
    mn_df = multinomial_by_constitution(df, tables_dir, fig_dir)
    sig_rows = mn_df[mn_df["sig_q05"]]
    logger.info("批3 多项 Logistic：%d / %d (体质×分型) 显著 (q<0.05)。"
                "OR 跨度最大 top-5:\n%s",
                len(sig_rows), len(mn_df),
                mn_df.reindex(mn_df["OR"].sub(1).abs().sort_values(ascending=False).index)
                [["y_type_label", "constitution", "OR", "OR_low", "OR_high",
                  "p_value", "p_fdr_bh"]].head(5).to_string(index=False))

    logger.info("Running 1C+ 连续积分主口径 …")
    cont_primary = constitution_continuous_model(
        df,
        tables_dir,
        fig_dir,
        covariates=res_c["primary_covariates"],
        output_name="q1c_continuous_primary.csv",
        fig_name="q1c_continuous_or.png",
        title="1C 主口径 — 9 体质连续积分 OR（不含定义式脂质变量）",
    )
    cont_primary.to_csv(tables_dir / "q1c_continuous_logit.csv", index=False, encoding="utf-8-sig")
    sig_primary = cont_primary[cont_primary["p_fdr_bh"].notna() & (cont_primary["p_fdr_bh"] < 0.05)]
    logger.info("1C+ 主口径 BH-FDR 显著的连续体质积分 (%d):\n%s",
                len(sig_primary),
                sig_primary[["feature", "OR", "OR_low", "OR_high", "p_fdr_bh"]].to_string(index=False))
    logger.info("Running 1C+ 连续积分敏感性（加入脂质变量与交互） …")
    cont_sensitivity = constitution_continuous_model(
        df,
        tables_dir,
        fig_dir,
        covariates=res_c["sensitivity_covariates"],
        output_name="q1c_continuous_sensitivity.csv",
        fig_name="q1c_continuous_or_sensitivity.png",
        title="1C 敏感性 — 9 体质连续积分 OR（加入脂质变量与交互）",
        interactions=[("s_tanshi", "TG"), ("s_tanshi", "BMI")],
    )
    sig_sensitivity = cont_sensitivity[
        cont_sensitivity["p_fdr_bh"].notna() & (cont_sensitivity["p_fdr_bh"] < 0.05)
    ]
    logger.info("1C+ 敏感性 BH-FDR 显著的连续体质积分 (%d):\n%s",
                len(sig_sensitivity),
                sig_sensitivity[["feature", "OR", "OR_low", "OR_high", "p_fdr_bh"]].to_string(index=False))
    interactions = cont_sensitivity[cont_sensitivity["feature"].str.startswith("int_")]
    logger.info("1C+ 敏感性交互项：\n%s", interactions.to_string(index=False))


if __name__ == "__main__":
    main()
