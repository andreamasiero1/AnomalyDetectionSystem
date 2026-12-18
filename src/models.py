"""Definizione e addestramento dei modelli di Anomaly Detection."""
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from src.preprocessing import make_scaler
from sklearn.svm import OneClassSVM

def make_isolation_forest(params, seed):
    """Crea la catena scaler + Isolation Forest, non ancora addestrata."""
    return Pipeline([
        ("scaler", make_scaler()),
        ("model", IsolationForest(**params, random_state=seed)),
    ])

def anomaly_scores(model, X):
    """Restituisce uno score per riga: più alto = più anomalo."""
    return -(model.score_samples(X))