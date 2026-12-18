"""
IDA (Intelligent Data Analytics) Module (src/analytics.py):
Handles pixel-level data sanitization (duplicates, NaN/Inf, domain/outlier filtering),
SCL quality audit tables, descriptive statistics (mean, std, quartiles, skew, kurtosis),
period-over-period feature shifts, correlation matrices, and EDA dataframes.
"""

import numpy as np
import pandas as pd
from src.config import FEATURE_BANDS


def clean_sampled_pixels(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Execute multi-stage IDA data cleaning on raw sampled satellite pixels:
      1. Drop exact duplicate pixel feature rows
      2. Replace +/-Inf with NaN and drop missing values
      3. Filter domain-invalid reflectance ([0, 1]) and spectral index ([-1, 1]) outliers
    Returns (clean_df, cleaning_log).
    """
    raw_count = len(raw_df)
    if raw_count == 0:
        return raw_df, {
            "raw_rows": 0,
            "duplicates_removed": 0,
            "nan_inf_removed": 0,
            "outliers_removed": 0,
            "after_outlier_filter": 0,
            "removed_rows": 0,
            "retention_pct": 0.0,
        }

    # Stage 1: Duplicate removal
    df_dedup = raw_df.drop_duplicates().copy()
    dups_removed = raw_count - len(df_dedup)

    # Stage 2: NaN / Inf removal
    df_nonan = df_dedup.replace([np.inf, -np.inf], np.nan).dropna().copy()
    nan_removed = len(df_dedup) - len(df_nonan)

    # Stage 3: Domain validity & outlier filtering
    valid_mask = pd.Series(True, index=df_nonan.index)
    for suffix in ["_before", "_after"]:
        for b in ["B4", "B8", "B11", "B12"]:
            col = f"{b}{suffix}"
            if col in df_nonan.columns:
                valid_mask &= df_nonan[col].between(0.0, 1.0)
        for idx in ["NDVI", "NDBI", "NBR"]:
            col = f"{idx}{suffix}"
            if col in df_nonan.columns:
                valid_mask &= df_nonan[col].between(-1.0, 1.0)

    clean_df = df_nonan[valid_mask].reset_index(drop=True)
    outliers_removed = len(df_nonan) - len(clean_df)
    total_removed = raw_count - len(clean_df)

    cleaning_log = {
        "raw_rows": raw_count,
        "duplicates_removed": dups_removed,
        "nan_inf_removed": nan_removed,
        "outliers_removed": outliers_removed,
        "after_outlier_filter": len(clean_df),
        "removed_rows": total_removed,
        "retention_pct": round(100.0 * len(clean_df) / raw_count, 2),
    }
    return clean_df, cleaning_log


def build_scl_audit_df(before_meta: dict, after_meta: dict) -> pd.DataFrame:
    """Combine Sentinel-2 SCL pixel-observation cleaning counts for Before and After windows."""
    rows = []
    for category, count in before_meta["scl_audit"].items():
        rows.append({"Category": category, "Observations": count, "Period": "Before"})
    for category, count in after_meta["scl_audit"].items():
        rows.append({"Category": category, "Observations": count, "Period": "After"})
    return pd.DataFrame(rows)


def compute_descriptive_stats(clean_df: pd.DataFrame) -> dict:
    """
    Compute full IDA statistical summaries for Before & After periods:
    - count, mean, std, min, 25%, 50%, 75%, max, skew, kurtosis
    - Mean & median shift table (After - Before)
    - Pearson correlation matrices
    """
    if clean_df.empty:
        empty = pd.DataFrame()
        return {
            "before_eda": empty,
            "after_eda": empty,
            "shift_table": empty,
            "corr_before": empty,
            "corr_after": empty,
        }

    def _summarize(suffix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        cols = [f"{b}{suffix}" for b in FEATURE_BANDS]
        sub = clean_df[cols].copy()
        sub.columns = FEATURE_BANDS
        desc = sub.describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
        desc["skew"] = sub.skew()
        desc["kurtosis"] = sub.kurtosis()
        desc = desc.round(4).reset_index().rename(columns={"index": "Feature"})
        corr = sub.corr().round(3)
        return desc, corr

    before_eda, corr_before = _summarize("_before")
    after_eda, corr_after = _summarize("_after")

    shift_rows = []
    for b in FEATURE_BANDS:
        b_mean = float(before_eda.loc[before_eda["Feature"] == b, "mean"].values[0])
        a_mean = float(after_eda.loc[after_eda["Feature"] == b, "mean"].values[0])
        b_med = float(before_eda.loc[before_eda["Feature"] == b, "50%"].values[0])
        a_med = float(after_eda.loc[after_eda["Feature"] == b, "50%"].values[0])
        shift_rows.append(
            {
                "Feature": b,
                "Before Mean": round(b_mean, 4),
                "After Mean": round(a_mean, 4),
                "Mean Shift (After - Before)": round(a_mean - b_mean, 4),
                "Before Median": round(b_med, 4),
                "After Median": round(a_med, 4),
                "Median Shift": round(a_med - b_med, 4),
            }
        )
    shift_table = pd.DataFrame(shift_rows)

    return {
        "before_eda": before_eda,
        "after_eda": after_eda,
        "shift_table": shift_table,
        "corr_before": corr_before,
        "corr_after": corr_after,
    }


def build_distribution_df(clean_df: pd.DataFrame, feature: str) -> pd.DataFrame:
    """Create a long-format dataframe for Before vs After histograms and box plots."""
    return pd.DataFrame(
        {
            "Value": pd.concat(
                [clean_df[f"{feature}_before"], clean_df[f"{feature}_after"]],
                ignore_index=True,
            ),
            "Period": ["Before"] * len(clean_df) + ["After"] * len(clean_df),
        }
    )


def build_scatter_df(
    clean_df: pd.DataFrame,
    x_feat: str = "NDVI",
    y_feat: str = "NDBI",
    max_points: int = 1500,
) -> pd.DataFrame:
    """Create a sampled dataframe for 2D spectral separability scatter plots."""
    df_sc = pd.DataFrame(
        {
            x_feat: pd.concat(
                [clean_df[f"{x_feat}_before"], clean_df[f"{x_feat}_after"]],
                ignore_index=True,
            ),
            y_feat: pd.concat(
                [clean_df[f"{y_feat}_before"], clean_df[f"{y_feat}_after"]],
                ignore_index=True,
            ),
            "Period": ["Before"] * len(clean_df) + ["After"] * len(clean_df),
        }
    )
    if len(df_sc) > max_points:
        df_sc = df_sc.sample(max_points, random_state=42).reset_index(drop=True)
    return df_sc