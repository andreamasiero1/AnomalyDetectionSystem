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


def load_dataset_2(path_dir):
    """Unisce ATT, MAG e IMU di dataset-2 in base al tempo e restituisce X, label e tempi."""
    # 1. legge i tre sensori
    att = pd.read_csv(f"{path_dir}/ATT/ALL_FAIL_LOG_ATT.csv")
    mag = pd.read_csv(f"{path_dir}/MAG/ALL_FAIL_LOG_MAG_0.csv")
    imu = pd.read_csv(f"{path_dir}/IMU/ALL_FAIL_LOG_IMU_0_Random.csv")

    # 2. stessi nomi in tutte le tabelle
    att = att.rename(columns={"lables": "labels"})
    imu = imu.rename(columns={"abTimeUS": "TimeUS"})

    # 3. il file IMU mescola due registrazioni: tiene solo quella dello stesso log di ATT.
    #    LineNo è la riga nel log originale: a parità di tempo deve essere vicina a quella di ATT
    line_attesa = np.interp(imu["TimeUS"], att["TimeUS"], att["LineNo"])
    imu = imu[(imu["LineNo"] - line_attesa).abs() < 200] 

    # 4. solo le colonne utili (le stesse feature di Fusion_Data); le label solo da ATT
    att = att[["TimeUS", "DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw", "ErrRP", "ErrYaw", "labels"]]
    mag = mag[["TimeUS", "MagX", "MagY", "MagZ"]]
    imu = imu[["TimeUS", "abGyrX", "abGyrY", "abGyrZ", "abAccX", "abAccY", "abAccZ"]]

    # 5. ordine di tempo, richiesto da merge_asof (le righe dell'IMU sono mescolate)
    att = att.sort_values("TimeUS", kind="stable")
    mag = mag.sort_values("TimeUS", kind="stable")
    imu = imu.sort_values("TimeUS", kind="stable")

    # 6. a ogni riga di ATT abbina la riga di MAG e di IMU più vicina nel tempo
    df = pd.merge_asof(att, mag, on="TimeUS", direction="nearest")
    df = pd.merge_asof(df, imu, on="TimeUS", direction="nearest")

    # 7. separa feature, label e tempi
    X = df.drop(columns=["TimeUS", "labels"])
    Y_multi = df["labels"].astype(int)
    timestamps = df["TimeUS"]

    print(f"Dataset: {path_dir}")
    print(f"Features: {X.shape[1]}, Samples: {len(X)}")
    print(f"Labels: {Y_multi.value_counts().to_dict()}")

    return X, Y_multi, timestamps
