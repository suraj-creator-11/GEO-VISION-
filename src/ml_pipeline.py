"""
Dual-Classifier AI Pipeline (src/ml_pipeline.py):
- Pulls Dynamic World V1 modal land-cover reference labels mapped to 4 GeoVision classes:
  0=Vegetation, 1=Built-up, 2=Water, 3=Bare land.
- Performs a spatial Train (65% West) / Held-Out Test (35% East) split to prevent spatial leakage.
- Trains TWO classifiers on the exact same training sample:
    1. Random Forest
    2. Gradient Boosting OR Support Vector Machine (SVM - RBF)
- Evaluates both on the held-out spatial test area with:
  Accuracy, Precision, Recall, Macro F1, Weighted F1, Multi-Class ROC-AUC (OvR),
  ROC Curves, Confusion Matrices, and Feature Importances.
- Uses GEE classifiers for full-ROI map rendering, hectare areas, and 4x4 transition matrix.
"""

from datetime import datetime, timedelta
import ee
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from src.config import (
    CLASS_NAMES,
    DW_DST_CLASSES,
    DW_SRC_CLASSES,
    FEATURE_BANDS,
)


def _expand_date_window(start_date: str, end_date: str, days: int = 60) -> tuple[str, str]:
    s = datetime.strptime(start_date, "%Y-%m-%d") - timedelta(days=days)
    e = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=days)
    return s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d")


def get_dynamic_world_labels(
    roi: ee.Geometry,
    start_date: str,
    end_date: str,
) -> ee.Image:
    dw = (
        ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
        .select("label")
    )
    if dw.size().getInfo() < 2:
        s_exp, e_exp = _expand_date_window(start_date, end_date, days=60)
        dw = (
            ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
            .filterBounds(roi)
            .filterDate(s_exp, e_exp)
            .select("label")
        )
    if dw.size().getInfo() == 0:
        raise ValueError(
            f"No Dynamic World reference scenes available near {start_date}..{end_date}."
        )

    dw_mode = dw.mode().clip(roi)
    return dw_mode.remap(DW_SRC_CLASSES, DW_DST_CLASSES).rename("label").toInt()


def split_roi_spatially(
    roi: ee.Geometry,
    train_fraction: float = 0.65,
) -> tuple[ee.Geometry, ee.Geometry]:
    coords = roi.bounds().coordinates().getInfo()[0]
    lons = [pt[0] for pt in coords]
    lats = [pt[1] for pt in coords]
    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)

    split_lon = min_lon + (max_lon - min_lon) * train_fraction
    train_box = ee.Geometry.Rectangle([min_lon, min_lat, split_lon, max_lat])
    test_box = ee.Geometry.Rectangle([split_lon, min_lat, max_lon, max_lat])

    return (
        roi.intersection(train_box, ee.ErrorMargin(10)),
        roi.intersection(test_box, ee.ErrorMargin(10)),
    )


def _fc_to_df(fc: ee.FeatureCollection) -> pd.DataFrame:
    features = fc.getInfo().get("features", [])
    rows = [f["properties"] for f in features]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    needed = FEATURE_BANDS + ["label"]
    df = df[needed].replace([np.inf, -np.inf], np.nan).dropna().copy()
    df["label"] = df["label"].astype(int)
    return df


def _compute_multiclass_roc(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_classes: np.ndarray,
) -> tuple[float, pd.DataFrame]:
    """Compute Macro One-vs-Rest ROC-AUC and per-class ROC curve points."""
    if len(model_classes) < 2:
        return 0.0, pd.DataFrame()

    y_bin = label_binarize(y_true, classes=model_classes)
    if len(model_classes) == 2:
        y_bin = np.column_stack([1 - y_bin[:, 0], y_bin[:, 0]])

    roc_rows = []
    aucs = []
    for idx, cid in enumerate(model_classes):
        if len(np.unique(y_bin[:, idx])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, idx], y_proba[:, idx])
        cls_auc = float(auc(fpr, tpr))
        aucs.append(cls_auc)
        cname = CLASS_NAMES[int(cid)]
        for f_val, t_val in zip(fpr, tpr):
            roc_rows.append(
                {
                    "FPR": round(float(f_val), 4),
                    "TPR": round(float(t_val), 4),
                    "Class": f"{cname} (AUC={cls_auc:.3f})",
                }
            )

    macro_auc = round(float(np.mean(aucs)), 4) if aucs else 0.0
    return macro_auc, pd.DataFrame(roc_rows)


def evaluate_sklearn_classifier(
    model,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    model_name: str,
) -> dict:
    """Evaluate a classifier on the held-out spatial test set including ROC-AUC & Feature Importance."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    model_classes = model.classes_

    present_labels = sorted(list(set(y_test) | set(y_pred)))
    present_names = [CLASS_NAMES[int(i)] for i in present_labels]

    acc = round(float(accuracy_score(y_test, y_pred)), 4)
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=present_labels,
        target_names=present_names,
        output_dict=True,
        zero_division=0,
    )
    cm_df = pd.DataFrame(
        confusion_matrix(y_test, y_pred, labels=present_labels),
        index=present_names,
        columns=present_names,
    )

    macro_auc, roc_df = _compute_multiclass_roc(y_test, y_proba, model_classes)

    metrics_rows = []
    for name in present_names:
        m = report_dict[name]
        metrics_rows.append(
            {
                "Class": name,
                "Precision": round(float(m["precision"]), 4),
                "Recall": round(float(m["recall"]), 4),
                "F1-Score": round(float(m["f1-score"]), 4),
                "Support": int(m["support"]),
            }
        )

    # Feature importance: native for tree models, permutation importance for kernel SVM
    if hasattr(model, "feature_importances_"):
        raw_imp = model.feature_importances_
    else:
        perm = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42)
        raw_imp = np.maximum(perm.importances_mean, 0.0)
        total_imp = raw_imp.sum()
        if total_imp > 0:
            raw_imp = raw_imp / total_imp

    importance_df = (
        pd.DataFrame({"Feature": FEATURE_BANDS, "Importance": np.round(raw_imp, 4)})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "model_name": model_name,
        "overall_accuracy": acc,
        "macro_roc_auc": macro_auc,
        "macro_precision": round(float(report_dict["macro avg"]["precision"]), 4),
        "macro_recall": round(float(report_dict["macro avg"]["recall"]), 4),
        "macro_f1": round(float(report_dict["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(report_dict["weighted avg"]["f1-score"]), 4),
        "metrics_df": pd.DataFrame(metrics_rows),
        "confusion_matrix_df": cm_df,
        "roc_df": roc_df,
        "importance_df": importance_df,
    }


def _compute_area_and_transitions(
    lc_before: ee.Image,
    lc_after: ee.Image,
    roi: ee.Geometry,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pixel_ha = ee.Image.pixelArea().divide(10000.0)

    def _area_by_class(lc_img: ee.Image) -> dict:
        res = (
            pixel_ha.addBands(lc_img)
            .reduceRegion(
                reducer=ee.Reducer.sum().group(groupField=1, groupName="class"),
                geometry=roi,
                scale=20,
                maxPixels=1e9,
            )
            .getInfo()
        )
        out = {i: 0.0 for i in CLASS_NAMES}
        for grp in res.get("groups", []):
            cid = int(grp["class"])
            if cid in out:
                out[cid] = float(grp["sum"])
        return out

    before_areas = _area_by_class(lc_before)
    after_areas = _area_by_class(lc_after)
    total_ha = max(sum(before_areas.values()), sum(after_areas.values()), 1e-6)

    area_rows = []
    for cid, cname in CLASS_NAMES.items():
        b_ha = round(before_areas[cid], 2)
        a_ha = round(after_areas[cid], 2)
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

    trans_img = lc_before.multiply(10).add(lc_after).rename("transition")
    trans_res = (
        pixel_ha.addBands(trans_img)
        .reduceRegion(
            reducer=ee.Reducer.sum().group(groupField=1, groupName="code"),
            geometry=roi,
            scale=20,
            maxPixels=1e9,
        )
        .getInfo()
    )
    trans_matrix = np.zeros((4, 4), dtype=float)
    for grp in trans_res.get("groups", []):
        code = int(grp["code"])
        b_cls, a_cls = code // 10, code % 10
        if 0 <= b_cls < 4 and 0 <= a_cls < 4:
            trans_matrix[b_cls, a_cls] = round(float(grp["sum"]), 2)

    names_ordered = [CLASS_NAMES[i] for i in range(4)]
    trans_df = pd.DataFrame(
        trans_matrix,
        index=[f"Before: {c}" for c in names_ordered],
        columns=[f"After: {c}" for c in names_ordered],
    )
    return pd.DataFrame(area_rows), trans_df


def run_dual_classifier_pipeline(
    before_img: ee.Image,
    after_img: ee.Image,
    roi: ee.Geometry,
    before_dates: tuple[str, str],
    after_dates: tuple[str, str],
    n_trees: int = 100,
    second_model_name: str = "Gradient Boosting",
) -> dict:
    dw_before = get_dynamic_world_labels(roi, before_dates[0], before_dates[1])
    dw_after = get_dynamic_world_labels(roi, after_dates[0], after_dates[1])
    train_geom, test_geom = split_roi_spatially(roi, train_fraction=0.65)

    train_fc = (
        before_img.select(FEATURE_BANDS)
        .addBands(dw_before)
        .stratifiedSample(
            numPoints=250, classBand="label", region=train_geom, scale=20, seed=42, geometries=False
        )
    ).merge(
        after_img.select(FEATURE_BANDS)
        .addBands(dw_after)
        .stratifiedSample(
            numPoints=250, classBand="label", region=train_geom, scale=20, seed=99, geometries=False
        )
    )

    test_fc = (
        before_img.select(FEATURE_BANDS)
        .addBands(dw_before)
        .stratifiedSample(
            numPoints=120, classBand="label", region=test_geom, scale=20, seed=7, geometries=False
        )
    ).merge(
        after_img.select(FEATURE_BANDS)
        .addBands(dw_after)
        .stratifiedSample(
            numPoints=120, classBand="label", region=test_geom, scale=20, seed=13, geometries=False
        )
    )

    train_df = _fc_to_df(train_fc)
    test_df = _fc_to_df(test_fc)
    train_count, test_count = len(train_df), len(test_df)

    if train_count < 20 or test_count < 10:
        raise ValueError("Too few valid labeled pixels in Train/Test split. Try a larger ROI or wider dates.")

    X_train, y_train = train_df[FEATURE_BANDS], train_df["label"].values
    X_test, y_test = test_df[FEATURE_BANDS], test_df["label"].values

    # Scikit-Learn evaluation (gives exact Accuracy, F1, Confusion Matrix, OvR ROC-AUC, ROC Curves & Feature Importance)
    rf_sk = RandomForestClassifier(n_estimators=int(n_trees), random_state=42)
    rf_sk.fit(X_train, y_train)
    rf_eval = evaluate_sklearn_classifier(rf_sk, X_test, y_test, "Random Forest")

    if second_model_name == "Gradient Boosting":
        m2_sk = GradientBoostingClassifier(n_estimators=int(n_trees), random_state=42)
    else:
        m2_sk = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42))
    m2_sk.fit(X_train, y_train)
    m2_eval = evaluate_sklearn_classifier(m2_sk, X_test, y_test, second_model_name)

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
        winner_name = rf_eval["model_name"]
        winner_eval, loser_eval = rf_eval, m2_eval
    else:
        winner_name = m2_eval["model_name"]
        winner_eval, loser_eval = m2_eval, rf_eval

    f1_diff = round(winner_eval["weighted_f1"] - loser_eval["weighted_f1"], 4)
    auc_diff = round(winner_eval["macro_roc_auc"] - loser_eval["macro_roc_auc"], 4)
    acc_diff = round((winner_eval["overall_accuracy"] - loser_eval["overall_accuracy"]) * 100, 2)
    winner_reason = (
        f"{winner_name} is better on the held-out spatial test area, achieving "
        f"{winner_eval['overall_accuracy']*100:.2f}% accuracy ({acc_diff:+.2f}% pts), "
        f"{winner_eval['weighted_f1']:.4f} Weighted F1 ({f1_diff:+.4f}), and "
        f"{winner_eval['macro_roc_auc']:.4f} Macro ROC-AUC ({auc_diff:+.4f}) compared to {loser_eval['model_name']}."
    )

    # GEE Classifiers for full-ROI tile maps & hectare calculations
    rf_gee = ee.Classifier.smileRandomForest(numberOfTrees=int(n_trees), seed=42).train(
        features=train_fc, classProperty="label", inputProperties=FEATURE_BANDS
    )
    if second_model_name == "Gradient Boosting":
        m2_gee = ee.Classifier.smileGradientTreeBoost(numberOfTrees=int(n_trees), seed=42).train(
            features=train_fc, classProperty="label", inputProperties=FEATURE_BANDS
        )
    else:
        m2_gee = ee.Classifier.libsvm(kernelType="RBF", gamma=0.5, cost=10).train(
            features=train_fc, classProperty="label", inputProperties=FEATURE_BANDS
        )

    rf_before = before_img.select(FEATURE_BANDS).classify(rf_gee).rename("rf_before").toInt()
    rf_after = after_img.select(FEATURE_BANDS).classify(rf_gee).rename("rf_after").toInt()
    m2_before = before_img.select(FEATURE_BANDS).classify(m2_gee).rename("m2_before").toInt()
    m2_after = after_img.select(FEATURE_BANDS).classify(m2_gee).rename("m2_after").toInt()

    win_before, win_after = (rf_before, rf_after) if winner_name == "Random Forest" else (m2_before, m2_after)
    area_df, transition_df = _compute_area_and_transitions(win_before, win_after, roi)

    return {
        "rf_before": rf_before,
        "rf_after": rf_after,
        "m2_before": m2_before,
        "m2_after": m2_after,
        "train_geom": train_geom,
        "test_geom": test_geom,
        "train_count": train_count,
        "test_count": test_count,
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
        "area_df": area_df,
        "transition_df": transition_df,
    }