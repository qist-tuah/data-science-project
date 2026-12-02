"""Evaluation metrics."""
import numpy as np
from sklearn.metrics import roc_curve


def compute_eer(y_true, scores):
    """Equal Error Rate.

    y_true : 1 = spoof (fake), 0 = bonafide (real)
    scores : higher = more likely spoof
    Returns (eer, threshold). EER is a fraction (0.05 = 5%).
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    fpr, tpr, thr = roc_curve(y_true, scores, pos_label=1)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])
