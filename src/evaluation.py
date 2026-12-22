"""Calcolo soglia, metriche (ROC-AUC, PR-AUC, F1, recall per classe) e grafici."""

import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, f1_score, recall_score, average_precision_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, precision_recall_curve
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

def plot_scores_by_class(scores, y_multi, label_names, threshold, save_path, title, log_scale=False):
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
    if log_scale:
        # utile per LOF: pochi score enormi schiaccerebbero le scatole
        ax.set_yscale("log")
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

def plot_roc_pr(scores, y_multi, threshold, save_path, title):
    """Disegna curva ROC e curva Precision-Recall affiancate, con il punto della soglia scelta."""
    labels = np.asarray(y_multi) > 0
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.5))

    # 1. punti delle curve, uno per ogni soglia possibile
    falsi_allarmi, recall, _ = roc_curve(labels, scores)
    precision, recall_pr, _ = precision_recall_curve(labels, scores)

    # 2. dove si trova il modello con la soglia scelta
    decisioni = scores > threshold
    fa_soglia = decisioni[~labels].mean()
    recall_soglia = recall_score(labels, decisioni)
    precision_soglia = precision_score(labels, decisioni)

    # 3. curva ROC (sinistra)
    ax_roc.plot(falsi_allarmi, recall, label=f"modello (AUC = {roc_auc_score(labels, scores):.3f})")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", label="caso")
    ax_roc.plot(fa_soglia, recall_soglia, marker="o", markersize=8, linestyle="none", color="black", label="soglia scelta")
    ax_roc.set_xlabel("Quota di falsi allarmi")
    ax_roc.set_ylabel("Recall (guasti trovati)")
    ax_roc.set_title("ROC")

    # 4. curva Precision-Recall (destra)
    ax_pr.plot(recall_pr, precision, label=f"modello (AUC = {average_precision_score(labels, scores):.3f})")
    ax_pr.axhline(y=labels.mean(), linestyle="--", color="gray", label=f"caso ({labels.mean():.2f})")
    ax_pr.plot(recall_soglia, precision_soglia, marker="o", markersize=8, linestyle="none", color="black", label="soglia scelta")
    ax_pr.set_xlabel("Recall (guasti trovati)")
    ax_pr.set_ylabel("Precision (allarmi corretti)")
    ax_pr.set_title("Precision-Recall")

    # 5. rifiniture comuni e salvataggio
    for ax in (ax_roc, ax_pr):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower right")
    fig.suptitle(title)
    ensure_dir(Path(save_path).parent)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path
