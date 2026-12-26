"""Pipeline di Anomaly Detection: addestra i modelli, li misura sul test e salva i grafici."""
import pandas as pd

from src.models import anomaly_scores, make_isolation_forest, make_one_class_svm, make_lof, make_autoencoder
from src.evaluation import (
    choose_threshold, compute_metrics, alarm_rate_by_class,
    plot_confusion_matrix, plot_scores_by_class, plot_roc_pr,
)
from src.utils import load_config, ensure_dir
from src.data_loader import load_dataset, load_dataset_2
from src.preprocessing import split_data_temporal



def run_model(sigla, nome, modello, d, cfg, cartella):
    """Addestra un modello, lo misura sul test, salva i 3 grafici e restituisce una riga di risultati."""
    q = cfg["evaluation"]["threshold_quantile"]

    # addestra solo sui voli normali
    modello.fit(d["X_train"])

    # sceglie la soglia sulla validation
    soglia = choose_threshold(anomaly_scores(modello, d["X_val"]), d["y_val"], q)

    # calcola score e metriche sul test
    scores = anomaly_scores(modello, d["X_test"])
    y_test = d["y_test_multi"]
    metriche = compute_metrics(scores, y_test, soglia)
    allarmi = alarm_rate_by_class(scores, y_test, soglia)

    # salva i grafici
    base = f"{cartella}/{sigla}"
    titolo = f"{nome} - test (quantile {q})"
    plot_confusion_matrix(metriche["confusion_matrix"], ["normale", "anomalia"], f"{base}_confusion_test.png", titolo)
    plot_scores_by_class(scores, y_test, cfg["data"]["label_names"], soglia,
                         f"{base}_scores_test.png", titolo, log_scale=(sigla == "lof"))
    plot_roc_pr(scores, y_test, soglia, f"{base}_roc_pr_test.png", titolo)

    # riga della tabella finale
    return {
        "modello": nome,
        "soglia": soglia,
        "falsi_allarmi": allarmi[0],
        "precision": metriche["precision"],
        "recall": metriche["recall"],
        "f1": metriche["f1"],
        "roc_auc": metriche["roc_auc"],
        "pr_auc": metriche["pr_auc"],
        "recall_gps": allarmi[1],
        "recall_acc": allarmi[2],
        "recall_motore": allarmi[3],
        "recall_rc": allarmi[4],
    }


def run_dataset(X, y_multi, params, cartella, cfg):
    """Divide i dati, esegue run_model su ogni modello e salva la tabella dei risultati."""
    # split temporale e cartella dei risultati
    d = split_data_temporal(X, y_multi, cfg["split"])
    cartella = ensure_dir(cartella)

    # modelli: sigla -> (nome, modello)
    modelli = {
        "if": ("Isolation Forest", make_isolation_forest(params["isolation_forest"], cfg["seed"])),
        "ocsvm": ("OneClassSVM", make_one_class_svm(params["ocsvm"])),
        "lof": ("LOF", make_lof(params["lof"])),
        "ae": ("Autoencoder", make_autoencoder(params["autoencoder_mlp"], cfg["seed"])),
    }

    # una riga di risultati per ogni modello
    righe = []
    for sigla, (nome, modello) in modelli.items():
        righe.append(run_model(sigla, nome, modello, d, cfg, cartella))

    # salva e stampa la tabella
    tabella = pd.DataFrame(righe)
    tabella.to_csv(f"{cartella}/summary.csv", index=False)
    print(tabella.round(3).to_string(index=False))


def main():
    """Esegue la stessa analisi su Fusion_Data e su dataset-2."""
    cfg = load_config()
    results_dir = cfg["paths"]["results_dir"]

    # file già fuso fornito dal professore
    X, y_multi, _ = load_dataset(cfg["paths"]["fusion_data"])
    run_dataset(X, y_multi, cfg["models"], f"{results_dir}/temporale", cfg)

    # sensori separati, uniti in base al tempo
    X, y_multi, _ = load_dataset_2(cfg["paths"]["dataset_2_dir"])
    run_dataset(X, y_multi, cfg["models_dataset_2"], f"{results_dir}/dataset2", cfg)


if __name__ == "__main__":
    main()
