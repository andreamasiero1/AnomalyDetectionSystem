"""Calcolo soglia, metriche (ROC-AUC, PR-AUC, F1, recall per classe) e grafici."""

import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, f1_score, recall_score, average_precision_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from pathlib import Path
from src.utils import ensure_dir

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

def plot_confusion_matrix(cm, labels, save_path, title):
    """Disegna la matrice di confusione e la salva come immagine in save_path."""
    display = ConfusionMatrixDisplay(cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    display.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(title)
    ax.set_xlabel("Decisione del modello")
    ax.set_ylabel("Verità")
    ensure_dir(Path(save_path).parent)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path

def plot_scores_by_class(scores, y_multi, label_names, threshold, save_path, title):
    """Disegna boxplot degli score per ogni classe e lo salva come immagine in save_path."""
    labels = np.asarray(y_multi)
    risultato = []
    labels_names = []
    for label in np.unique(labels):
        scores_del_tipo = scores[labels == label]
        risultato.append(scores_del_tipo)
        labels_names.append(label_names[int(label)])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(risultato, tick_labels=labels_names)
    ax.tick_params(axis="x", rotation=20)
    ax.axhline(y=threshold, linestyle="--", color="dimgray", label="soglia")
    ax.set_title(title)
    ax.set_xlabel("Classe")
    ax.set_ylabel("score di anomalia (più alto = più anomalo)")
    ax.legend()
    ensure_dir(Path(save_path).parent)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path

def plot_roc_pr(scores, y_multi, save_path_roc, save_path_pr, threshold, title_roc, title_pr):
    """Disegna ROC e PR curve e le salva come immagini."""
    