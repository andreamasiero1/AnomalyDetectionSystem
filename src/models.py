"""Definizione e addestramento dei modelli di Anomaly Detection."""
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from src.preprocessing import make_scaler
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
import pandas as pd
from sklearn.model_selection import PredefinedSplit
from sklearn.metrics import roc_auc_score
import numpy as np
from sklearn.model_selection import GridSearchCV

def make_isolation_forest(params, seed):
    """Crea la catena scaler + Isolation Forest, non ancora addestrata."""
    return Pipeline([
        ("scaler", make_scaler()),
        ("model", IsolationForest(**params, random_state=seed)),
    ])

def make_one_class_svm(params):
    """Crea la catena scaler + One-Class SVM, non ancora addestrata."""
    return Pipeline([
        ("scaler", make_scaler()),
        #parametro seed non viene usato perche OneClassSVM non ha random_state
        ("model", OneClassSVM(**params)),
    ])

def make_lof(params):
    """Crea la catena scaler + Local Outlier Factor, non ancora addestrata."""
    return Pipeline([
        ("scaler", make_scaler()),
        ("model", LocalOutlierFactor(**params, novelty=True)),
    ])

def anomaly_scores(model, X):
    """Restituisce uno score per riga: più alto = più anomalo."""
    return -(model.score_samples(X))

def tune_model(model, param_grid, x_train, x_val, y_val):
    """Cerca gli iperparametri migliori: addestra sul train, misura la ROC-AUC sulla validation."""
    # 1. un'unica tabella: prima il train, poi la validation
    X_search = pd.concat([x_train, x_val], ignore_index=True)
    # 2. una label per ogni riga: il train è tutto normale (0)
    y_search = np.concatenate([np.zeros(len(x_train), dtype=int), y_val])
    # 3. -1 = riga di train (solo per addestrare), 0 = riga di validation (per misurare)
    test_fold = np.concatenate([np.full(len(x_train), -1), np.zeros(len(x_val), dtype=int)])
    cv = PredefinedSplit(test_fold)
    # 4. prova ogni combinazione della griglia; refit=False: il modello finale
    #    si riaddestra a parte solo sul train, mai sui guasti della validation
    ricerca = GridSearchCV(model, param_grid, scoring=roc_auc_scorer, cv=cv, refit=False)
    ricerca.fit(X_search, y_search)
    # 5. impostazione migliore + tabella con tutti i punteggi
    risultati = pd.DataFrame({
        "params": ricerca.cv_results_["params"],
        "roc_auc": ricerca.cv_results_["mean_test_score"],
    })
    return ricerca.best_params_, risultati


def roc_auc_scorer(estimator, X, y):
    """Metrica per GridSearchCV: ROC-AUC calcolata sugli score di anomalia."""
    return roc_auc_score(y, anomaly_scores(estimator, X))
