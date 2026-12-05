import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate(y_true, scores, top_fraction=0.01):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)

    top_k = int(np.ceil(len(scores) * top_fraction))
    top_index = np.argsort(scores)[::-1][:top_k]
    frauds_in_top = int(y_true[top_index].sum())

    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "frauds_in_top_1pct": frauds_in_top,
        "precision_top_1pct": float(frauds_in_top / top_k),
        "recall_top_1pct": float(frauds_in_top / y_true.sum()),
    }