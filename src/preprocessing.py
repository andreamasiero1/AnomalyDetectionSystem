"""Preparazione dati: label binaria, split Train/Val/Test senza leakage e scaling."""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def make_binary_labels(y_multi):
    """Trasforma le label multi-classe in binarie (0/1)."""
    return (y_multi > 0).astype(int)

def split_data(X, y_multi, split_cfg, seed):
    """Divide i dati in train (solo normali), validation e test."""
    y_bin = make_binary_labels(y_multi)

    idx_norm = X.index[y_bin == 0]
    idx_anom = X.index[y_bin == 1]

    idx_train, idx_rest = train_test_split(idx_norm, train_size=split_cfg["train_nominal_ratio"], random_state=seed)

    idx_val_norm, idx_test_norm = train_test_split(idx_rest,train_size=split_cfg["val_nominal_share_of_rest"], random_state=seed)

    idx_val_anom, idx_test_anom = train_test_split(idx_anom, train_size=split_cfg["val_anomaly_ratio"], random_state=seed, stratify=y_multi.loc[idx_anom])

    idx_val = np.concatenate([idx_val_norm, idx_val_anom])
    idx_test = np.concatenate([idx_test_norm, idx_test_anom])

    return {        
        "X_train": X.loc[idx_train],
        "X_val": X.loc[idx_val],
        "y_val": y_bin.loc[idx_val],
        "y_val_multi": y_multi.loc[idx_val],
        "X_test": X.loc[idx_test],
        "y_test": y_bin.loc[idx_test],
        "y_test_multi": y_multi.loc[idx_test],
    }

def make_scaler():
    """Crea uno scaler basato sui dati di training."""
    return StandardScaler()