"""
Reproducible Model Evaluation Script for AI in Healthcare.
Runs Stratified 3-Fold Cross-Validation on data/symptoms.csv (27 records across
9 disease classes, 3 records per class) using ClinicalDiseasePredictor and computes
Accuracy, Macro Precision, Macro Recall, Macro F1-Score, Macro OvR ROC-AUC, and
the 9x9 Confusion Matrix.
"""

import csv
import json
import os
from collections import defaultdict
from model_engine import ClinicalDiseasePredictor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "symptoms.csv")
REPORT_PATH = os.path.join(BASE_DIR, "reports", "evaluation_metrics.json")


def load_dataset(path=DATA_PATH):
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        feature_names = [col.strip() for col in header[:-1]]
        X, y = [], []
        for row in reader:
            if not row:
                continue
            X.append([int(v) for v in row[:-1]])
            y.append(row[-1].strip())
    return feature_names, X, y


def compute_binary_roc_auc(y_true_bin, y_scores):
    """Exact ROC-AUC via trapezoidal rule over sorted descending scores."""
    pos_total = sum(y_true_bin)
    neg_total = len(y_true_bin) - pos_total
    if pos_total == 0 or neg_total == 0:
        return 0.0

    paired = sorted(zip(y_scores, y_true_bin), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    prev_fpr = 0.0
    prev_tpr = 0.0
    auc = 0.0
    i = 0
    while i < len(paired):
        score = paired[i][0]
        while i < len(paired) and paired[i][0] == score:
            if paired[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        tpr = tp / pos_total
        fpr = fp / neg_total
        auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2.0
        prev_fpr, prev_tpr = fpr, tpr
    return round(auc, 4)


def evaluate_stratified_kfold(n_splits=3):
    feature_names, X, y = load_dataset()
    classes = sorted(set(y))
    by_class = defaultdict(list)
    for idx, label in enumerate(y):
        by_class[label].append(idx)

    folds = [[] for _ in range(n_splits)]
    for cls in classes:
        for i, sample_idx in enumerate(by_class[cls]):
            folds[i % n_splits].append(sample_idx)

    y_true_all = []
    y_pred_all = []
    y_prob_all = []
    backend_used = None

    for fold_idx in range(n_splits):
        val_set = set(folds[fold_idx])
        X_train = [X[i] for i in range(len(X)) if i not in val_set]
        y_train = [y[i] for i in range(len(y)) if i not in val_set]
        X_val = [X[i] for i in range(len(X)) if i in val_set]
        y_val = [y[i] for i in range(len(y)) if i in val_set]

        clf = ClinicalDiseasePredictor(feature_names, classes)
        clf.fit(X_train, y_train)
        backend_used = (
            "Scikit-Learn SVC (linear, probability=True)"
            if clf.sklearn_model is not None
            else "Calibrated Multinomial Likelihood Engine (fallback)"
        )

        preds = list(clf.predict(X_val))
        probs = [list(p) for p in clf.predict_proba(X_val)]
        y_true_all.extend(y_val)
        y_pred_all.extend(preds)
        y_prob_all.extend(probs)

    total = len(y_true_all)
    correct = sum(1 for yt, yp in zip(y_true_all, y_pred_all) if yt == yp)
    accuracy = round(correct / total, 4) if total else 0.0

    # Per-class precision, recall, F1, ROC-AUC, and confusion matrix
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    cm = [[0 for _ in classes] for _ in classes]
    for yt, yp in zip(y_true_all, y_pred_all):
        cm[cls_to_idx[yt]][cls_to_idx[yp]] += 1

    per_class = {}
    precisions, recalls, f1s, aucs = [], [], [], []
    for c_idx, cls in enumerate(classes):
        tp = cm[c_idx][c_idx]
        fp = sum(cm[r][c_idx] for r in range(len(classes)) if r != c_idx)
        fn = sum(cm[c_idx][c] for c in range(len(classes)) if c != c_idx)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        bin_true = [1 if yt == cls else 0 for yt in y_true_all]
        bin_scores = [p[c_idx] for p in y_prob_all]
        roc_auc = compute_binary_roc_auc(bin_true, bin_scores)

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        aucs.append(roc_auc)
        per_class[cls] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc_ovr": roc_auc,
            "support": sum(cm[c_idx]),
        }

    metrics = {
        "evaluation_protocol": f"Stratified {n_splits}-Fold Cross-Validation",
        "classifier_backend": backend_used,
        "dataset_rows": len(X),
        "num_features": len(feature_names),
        "num_classes": len(classes),
        "classes": classes,
        "accuracy": accuracy,
        "macro_precision": round(sum(precisions) / len(classes), 4),
        "macro_recall": round(sum(recalls) / len(classes), 4),
        "macro_f1": round(sum(f1s) / len(classes), 4),
        "macro_roc_auc_ovr": round(sum(aucs) / len(classes), 4),
        "confusion_matrix": cm,
        "per_class_metrics": per_class,
    }

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    m = evaluate_stratified_kfold()
    print(f"Protocol:         {m['evaluation_protocol']}")
    print(f"Backend:          {m['classifier_backend']}")
    print(f"Samples/Features: {m['dataset_rows']} samples x {m['num_features']} binary symptoms ({m['num_classes']} classes)")
    print(f"Accuracy:         {m['accuracy'] * 100:.2f}%")
    print(f"Macro Precision:  {m['macro_precision'] * 100:.2f}%")
    print(f"Macro Recall:     {m['macro_recall'] * 100:.2f}%")
    print(f"Macro F1-Score:   {m['macro_f1'] * 100:.2f}%")
    print(f"Macro ROC-AUC:    {m['macro_roc_auc_ovr']:.4f}")
