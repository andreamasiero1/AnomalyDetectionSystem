"""Caricamento e pulizia iniziale dei dataset (Fusion_Data.csv e dataset-2)."""
from pathlib import Path
import pandas as pd
import numpy as np

def load_dataset(csv_path, label_col="labels", timestamp_col="timestamp"):
    """Carica il dataset CSV, esegue la pulizia iniziale e converte i timestamp."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"File non trovato: {csv_path}")
    
    #legge il CSV in pandas
    df = pd.read_csv(csv_path)

    #pulisce eventuali spazi nei nomi delle colonne
    df.columns = df.columns.str.strip()
    
    #rinomina colonna label se serve
    if "lables" in df.columns and "labels" not in df.columns:
        df.rename(columns={"lables":"labels"}, inplace=True)
    if "labels.1" in df.columns:
        df.drop(columns=["labels.1"], inplace=True)
    
    #insieme di colonne da non usare come features
    non_features_cols = {label_col, timestamp_col, "LineNo", "LineNO", "TimeUS", "abTimeUS"} 

    #seleziona solo le colonne che non sono in non_features_cols
    feature_cols = [c for c in df.columns if c not in non_features_cols]

    #converti df[feature_cols] in numerico
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")

    #sostituisci valori infiniti con nan
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    #elimina righe che contengono almeno un valore nan
    df.dropna(subset=feature_cols + [label_col], inplace=True)
    df.drop_duplicates(subset=feature_cols, keep=False, inplace=True)

    #resetta indice e ordinamento temporale
    if timestamp_col in df.columns:
        df.sort_values(by=timestamp_col, kind="stable", inplace=True)
    df.reset_index(drop=True, inplace=True)

    #Estrazione
    X= df[feature_cols].copy()
    Y_multi = df[label_col].astype(int).copy()

    #controllo timestamps
    timestamps = df[timestamp_col].copy() if timestamp_col in df.columns else None

    #stampa un breve riepilogo
    print(f"Dataset: {csv_path}")
    print(f"Features: {len(feature_cols)}, Samples: {len(df)}")
    print(f"Labels: {df[label_col].value_counts().to_dict()}")

    return X, Y_multi, timestamps
        

    
        
   
   

