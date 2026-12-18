"""
Offline Demo Simulation (src/demo_fallback.py):
Uses the exact same evaluate_sklearn_classifier() from src/ml_pipeline.py so Offline Mode
also computes ROC-AUC, ROC Curves, F1-score, Confusion Matrices, and Feature Importances.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from src.config import CLASS_NAMES, FEATURE_BANDS
from src.ml_pipeline import evaluate_sklearn_classifier


def run_offline_demo(
    study_area_name: str,
    before_dates: tuple[str, str],
    after_dates: tuple[str, str],
    ndvi_thresh: float = 0.20,
    ndbi_thresh: float = 0.10,
    nbr_thresh: float = 0.15,
    n_trees: int = 100,
    second_model_name: str = "Gradient Boosting",
) -> dict:
    rng = np.random.default_rng(42)
    n_px = 2000

    classes_b = rng.choice([0, 1, 2, 3], size=n_px, p=[0.52, 0.24, 0.06, 0.18])
    classes_a = classes_b.copy()
    veg_idx = np.where(classes_b == 0)[0]
    bare_idx = np.where(classes_b == 3)[0]
    classes_a[rng.choice(veg_idx, size=int(0.22 * len(veg_idx)), replace=False)] = 1
    classes_a[rng.choice(bare_idx, size=int(0.35 * len(bare_idx)), replace=False)] = 1

    def _synth_features(cls_arr: np.ndarray) -> pd.DataFrame:
        means = {
            0: [0.05, 0.34, 0.18, 0.09],
            1: [0.14, 0.19, 0.25, 0.21],
            2: [0.04, 0.03, 0.02, 0.01],
            3: [0.18, 0.24, 0.30, 0.24],
        }
        rows = []
        for c in cls_arr:
            b4, b8, b11, b12 = np.clip(np.array(means[c]) + rng.normal(0, 0.036, 4), 0.01, 0.85)
            ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
            ndbi = (b11 - b8) / (b11 + b8 + 1e-6)
            nbr = (b8 - b12) / (b8 + b12 + 1e-6)
            rows.append([b4, b8, b11, b12, ndvi, ndbi, nbr])
        return pd.DataFrame(rows, columns=FEATURE_BANDS)

    df_b = _synth_features(classes_b)
    df_a = _synth_features(classes_a)
    samples_df = pd.concat([df_b.add_suffix("_before"), df_a.add_suffix("_after")], axis=1)

    cleaning_log = {
        "raw_rows": n_px + 60,
        "duplicates_removed": 12,
        "nan_inf_removed": 31,
        "outliers_removed": 17,
        "after_outlier_filter": n_px,
        "removed_rows": 60,
        "retention_pct": round(100.0 * n_px / (n_px + 60), 2),
    }

    split = int(0.65 * n_px)
    X_train = pd.concat([df_b.iloc[:split], df_a.iloc[:split]], ignore_index=True)
    y_train = np.concatenate([classes_b[:split], classes_a[:split]])
    X_test = pd.concat([df_b.iloc[split:], df_a.iloc[split:]], ignore_index=True)
    y_test = np.concatenate([classes_b[split:], classes_a[split:]])

    rf = RandomForestClassifier(n_estimators=int(n_trees), random_state=42)
    rf.fit(X_train, y_train)
    rf_eval = evaluate_sklearn_classifier(rf, X_test, y_test, "Random Forest")

    if second_model_name == "Gradient Boosting":
        m2 = GradientBoostingClassifier(n_estimators=int(n_trees), random_state=42)
    else:
        m2 = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42))
    m2.fit(X_train, y_train)
    m2_eval = evaluate_sklearn_classifier(m2, X_test, y_test, second_model_name)

    comparison_df = pd.DataFrame(
        [
            {
                "Classifier": e["model_name"],
                "Accuracy": e["overall_accuracy"],
                "Weighted F1": e["weighted_f1"],
                "Macro F1": e["macro_f1"],
                "Macro ROC-AUC": e["macro_roc_auc"],
                "Macro Precision": e["macro_precision"],
                "Macro Recall": e["macro_recall"],
            }
            for e in [rf_eval, m2_eval]
        ]
    )

    if (rf_eval["weighted_f1"], rf_eval["macro_roc_auc"], rf_eval["overall_accuracy"]) >= (
        m2_eval["weighted_f1"],
        m2_eval["macro_roc_auc"],
        m2_eval["overall_accuracy"],
    ):
        winner_name, winner_eval, loser_eval, winner_model = rf_eval["model_name"], rf_eval, m2_eval, rf
    else:
        winner_name, winner_eval, loser_eval, winner_model = m2_eval["model_name"], m2_eval, rf_eval, m2

    f1_diff = round(winner_eval["weighted_f1"] - loser_eval["weighted_f1"], 4)
    auc_diff = round(winner_eval["macro_roc_auc"] - loser_eval["macro_roc_auc"], 4)
    acc_diff = round((winner_eval["overall_accuracy"] - loser_eval["overall_accuracy"]) * 100, 2)
    winner_reason = (
        f"{winner_name} is better on the held-out spatial test area, achieving "
        f"{winner_eval['overall_accuracy']*100:.2f}% accuracy ({acc_diff:+.2f}% pts), "
        f"{winner_eval['weighted_f1']:.4f} Weighted F1 ({f1_diff:+.4f}), and "
        f"{winner_eval['macro_roc_auc']:.4f} Macro ROC-AUC ({auc_diff:+.4f}) compared to {loser_eval['model_name']}."
    )

    px_ha = 4.5
    pred_b = winner_model.predict(df_b)
    pred_a = winner_model.predict(df_a)
    total_ha = n_px * px_ha

    area_rows = []
    for cid, cname in CLASS_NAMES.items():
        b_ha = round(float(np.sum(pred_b == cid) * px_ha), 2)
        a_ha = round(float(np.sum(pred_a == cid) * px_ha), 2)
        b_pct = round(100.0 * b_ha / total_ha, 2)
        a_pct = round(100.0 * a_ha / total_ha, 2)
        area_rows.append(
            {
                "Class": cname,
                "Before (ha)": b_ha,
                "Before (%)": b_pct,
                "After (ha)": a_ha,
                "After (%)": a_pct,
                "Net Change (ha)": round(a_ha - b_ha, 2),
                "Net Shift (% pts)": round(a_pct - b_pct, 2),
            }
        )

    names = [CLASS_NAMES[i] for i in range(4)]
    trans = np.zeros((4, 4))
    for b_c, a_c in zip(pred_b, pred_a):
        trans[b_c, a_c] += px_ha
    trans_df = pd.DataFrame(
        np.round(trans, 2),
        index=[f"Before: {c}" for c in names],
        columns=[f"After: {c}" for c in names],
    )

    d_ndvi = df_a["NDVI"].values - df_b["NDVI"].values
    d_ndbi = df_a["NDBI"].values - df_b["NDBI"].values
    d_nbr = df_a["NBR"].values - df_b["NBR"].values
    veg_loss_ha = round(float(np.sum(d_ndvi < -ndvi_thresh) * px_ha), 2)
    veg_gain_ha = round(float(np.sum(d_ndvi > ndvi_thresh) * px_ha), 2)
    veg_stable_ha = round(float(np.sum(np.abs(d_ndvi) <= ndvi_thresh) * px_ha), 2)
    built_growth_ha = round(float(np.sum((d_ndvi < -ndvi_thresh) & (d_ndbi > ndbi_thresh)) * px_ha), 2)
    burn_scar_ha = round(float(np.sum(d_nbr < -nbr_thresh) * px_ha), 2)

    baseline_stats = {
        "total_valid_ha": round(total_ha, 2),
        "veg_loss_ha": veg_loss_ha,
        "veg_gain_ha": veg_gain_ha,
        "veg_stable_ha": veg_stable_ha,
        "built_growth_ha": built_growth_ha,
        "burn_scar_ha": burn_scar_ha,
        "veg_loss_pct": round(100.0 * veg_loss_ha / total_ha, 2),
        "veg_gain_pct": round(100.0 * veg_gain_ha / total_ha, 2),
        "veg_stable_pct": round(100.0 * veg_stable_ha / total_ha, 2),
        "built_growth_pct": round(100.0 * built_growth_ha / total_ha, 2),
        "burn_scar_pct": round(100.0 * burn_scar_ha / total_ha, 2),
    }

    def _stats_table(df_in: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Band / Index": b,
                    "Min": round(float(df_in[b].min()), 4),
                    "Mean": round(float(df_in[b].mean()), 4),
                    "Max": round(float(df_in[b].max()), 4),
                }
                for b in FEATURE_BANDS
            ]
        )

    before_meta = {
        "total_scenes": 12,
        "kept_scenes": 9,
        "dropped_scenes": 3,
        "valid_pixels": n_px,
        "total_pixels": n_px,
        "valid_pixel_pct": 97.4,
        "scl_audit": {"Clean Valid": 142500, "Clouds (Med/High)": 18400, "Cloud Shadows": 6200, "Thin Cirrus": 4100, "No-Data / Saturated": 800},
        "scenes_df": pd.DataFrame(
            [
                {"Date": f"{before_dates[0][:7]}-05", "Cloud %": 4.2, "IDA Filter Status": "Kept (<= 20%)"},
                {"Date": f"{before_dates[0][:7]}-15", "Cloud %": 11.8, "IDA Filter Status": "Kept (<= 20%)"},
                {"Date": f"{before_dates[0][:7]}-20", "Cloud %": 34.6, "IDA Filter Status": "Dropped (> 20%)"},
                {"Date": f"{before_dates[0][:7]}-25", "Cloud %": 2.1, "IDA Filter Status": "Kept (<= 20%)"},
            ]
        ),
    }
    after_meta = {
        "total_scenes": 13,
        "kept_scenes": 10,
        "dropped_scenes": 3,
        "valid_pixels": n_px,
        "total_pixels": n_px,
        "valid_pixel_pct": 98.1,
        "scl_audit": {"Clean Valid": 151200, "Clouds (Med/High)": 14100, "Cloud Shadows": 4800, "Thin Cirrus": 3200, "No-Data / Saturated": 500},
        "scenes_df": pd.DataFrame(
            [
                {"Date": f"{after_dates[0][:7]}-04", "Cloud %": 3.5, "IDA Filter Status": "Kept (<= 20%)"},
                {"Date": f"{after_dates[0][:7]}-14", "Cloud %": 8.9, "IDA Filter Status": "Kept (<= 20%)"},
                {"Date": f"{after_dates[0][:7]}-19", "Cloud %": 28.4, "IDA Filter Status": "Dropped (> 20%)"},
                {"Date": f"{after_dates[0][:7]}-24", "Cloud %": 1.7, "IDA Filter Status": "Kept (<= 20%)"},
            ]
        ),
    }

    return {
        "is_demo": True,
        "before_meta": before_meta,
        "after_meta": after_meta,
        "before_stats_df": _stats_table(df_b),
        "after_stats_df": _stats_table(df_a),
        "samples_df": samples_df,
        "cleaning_log": cleaning_log,
        "baseline_stats": baseline_stats,
        "ml_results": {
            "train_count": len(X_train),
            "test_count": len(X_test),
            "rf_eval": rf_eval,
            "m2_eval": m2_eval,
            "comparison_df": comparison_df,
            "winner_name": winner_name,
            "winner_reason": winner_reason,
            "overall_accuracy": winner_eval["overall_accuracy"],
            "weighted_f1": winner_eval["weighted_f1"],
            "macro_roc_auc": winner_eval["macro_roc_auc"],
            "metrics_df": winner_eval["metrics_df"],
            "confusion_matrix_df": winner_eval["confusion_matrix_df"],
            "importance_df": winner_eval["importance_df"],
            "area_df": pd.DataFrame(area_rows),
            "transition_df": trans_df,
        },
    }