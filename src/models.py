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
from sklearn.neural_network import MLPRegressor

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
        # OneClassSVM non usa il seed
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
    # unisce train e validation
    X_search = pd.concat([x_train, x_val], ignore_index=True)
    # il train è tutto normale (0)
    y_search = np.concatenate([np.zeros(len(x_train), dtype=int), y_val])
    # -1 = train, 0 = validation
    test_fold = np.concatenate([np.full(len(x_train), -1), np.zeros(len(x_val), dtype=int)])
    cv = PredefinedSplit(test_fold)
    # prova tutte le combinazioni, senza riaddestrare sulla validation
    ricerca = GridSearchCV(model, param_grid, scoring=roc_auc_scorer, cv=cv, refit=False)
    ricerca.fit(X_search, y_search)
    # tabella con tutti i punteggi
    risultati = pd.DataFrame({
        "params": ricerca.cv_results_["params"],
        "roc_auc": ricerca.cv_results_["mean_test_score"],
    })
    return ricerca.best_params_, risultati


def roc_auc_scorer(estimator, X, y):
    """Metrica per GridSearchCV: ROC-AUC calcolata sugli score di anomalia."""
    return roc_auc_score(y, anomaly_scores(estimator, X))

class Autoencoder(MLPRegressor):
    """Autoencoder per Anomaly Detection, basato su MLPRegressor di sklearn."""
    def fit(self, X, y=None):
        """Addestra l'autoencoder a ricostruire X da X."""
        return super().fit(X, X)
    def score_samples(self, X):
        """Restituisce uno score per riga: più alto = più normale."""
        ricostruzione = self.predict(X)
        mse = np.mean((X - ricostruzione) ** 2, axis=1)
        return -mse
def make_autoencoder(params, seed):
    """Crea la catena scaler + Autoencoder, non ancora addestrata."""
    return Pipeline([
        ("scaler", make_scaler()),
        ("model", Autoencoder(**params, random_state=seed)),
    ])