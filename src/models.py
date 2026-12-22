"""Definizione e addestramento dei modelli di Anomaly Detection."""
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from src.preprocessing import make_scaler
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor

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