"""Random Forest land-cover classifier with a spatially held-out test area."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score
from .constants import CLASS_NAMES
from .indices import feature_stack


def _flat(comp, labels=None):
    F = feature_stack(comp.bands).reshape(-1, 7)
    ok = comp.valid.reshape(-1) & np.all(np.isfinite(F), axis=1)
    if labels is not None:
        ok &= (labels.reshape(-1) < len(CLASS_NAMES))
    return F, ok


def train_rf(comp, labels, train_frac=0.5, n_samples=20000, n_estimators=100, seed=0):
    """Train on the left `train_frac` of columns; return (model, test_mask) where test_mask = right-hand area."""
    H, W = labels.shape
    split = int(W * train_frac)
    F, ok = _flat(comp, labels)
    cols = np.tile(np.arange(W), H)
    tr = np.where(ok & (cols < split))[0]
    rng = np.random.default_rng(seed)
    tr = rng.choice(tr, size=min(n_samples, len(tr)), replace=False)
    rf = RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced", n_jobs=-1,
                                random_state=seed, min_samples_leaf=2)
    rf.fit(F[tr], labels.reshape(-1)[tr])
    test_mask = np.zeros((H, W), bool)
    test_mask[:, split:] = True
    return rf, test_mask


def predict_map(rf, comp):
    F, ok = _flat(comp)
    out = np.full(F.shape[0], 255, np.uint8)
    out[ok] = rf.predict(F[ok])
    return out.reshape(comp.shape)


def evaluate(pred, ref, mask):
    """Confusion matrix + per-class precision/recall/F1/IoU on `mask` (held-out area)."""
    m = mask & (ref < len(CLASS_NAMES)) & (pred < len(CLASS_NAMES))
    y, p = ref[m], pred[m]
    k = list(range(len(CLASS_NAMES)))
    cm = confusion_matrix(y, p, labels=k)
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=k, zero_division=0)
    iou = [cm[i, i] / max(cm[i].sum() + cm[:, i].sum() - cm[i, i], 1) for i in k]
    return {
        "n_test_pixels": int(m.sum()),
        "overall_accuracy": round(float(accuracy_score(y, p)), 4),
        "macro_f1": round(float(np.mean(f1)), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": {CLASS_NAMES[i]: {"precision": round(float(pr[i]), 4), "recall": round(float(rc[i]), 4),
                                       "f1": round(float(f1[i]), 4), "iou": round(float(iou[i]), 4),
                                       "support": int(sup[i])} for i in k},
    }


def binary_scores(pred, ref, mask):
    p, r = pred[mask], ref[mask]
    tp, fp, fn = int((p & r).sum()), int((p & ~r).sum()), int((~p & r).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "iou": round(tp / max(tp + fp + fn, 1), 4)}
