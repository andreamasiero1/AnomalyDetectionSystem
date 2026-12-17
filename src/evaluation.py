"""Calcolo soglia, metriche (ROC-AUC, PR-AUC, F1, recall per classe) e grafici."""

import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, f1_score, recall_score, average_precision_score, confusion_matrix

def choose_threshold(scores, y_true, quantile):
    """Sceglie la soglia usando solo gli score delle righe normali."""
    normal_scores = scores[y_true == 0]
    # usaimo il quantile ovvero un 
    return float(np.quantile(normal_scores, quantile, method="higher"))

def alarm_rate_by_class(scores, y_multi, threshold):
    """Quota di righe segnalate come anomale, per ogni label."""
    alarms = scores > threshold
    labels=np.asanyarray(y_multi)
    risultato = {}
    for label in np.unique(labels):
        righe_del_tipo = labels == label
        allarmi_del_tipo = alarms[righe_del_tipo]
        risultato[int(label)] = float(allarmi_del_tipo.mean())
    return risultato

def compute_metrics(scores, y_multi, threshold):
    """Calcola metriche di classificazione binaria e multi-classe."""
    y_pred = (scores > threshold).astype(int)
    return {
        "precision": float(precision_score(y_multi > 0, y_pred)),
        "recall": float(recall_score(y_multi > 0, y_pred)),
        "f1": float(f1_score(y_multi > 0, y_pred)),
        "roc_auc": float(roc_auc_score(y_multi > 0, scores)),
        "pr_auc": float(average_precision_score(y_multi > 0, scores)),
        "confusion_matrix": confusion_matrix(y_multi > 0, y_pred),
    }