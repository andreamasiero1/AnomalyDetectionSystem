# AnomalyDetectionSystem — Guida Passo-Passo allo Sviluppo del Progetto

Progetto di **Anomaly Detection** su telemetria di volo (log ArduPilot / sensori UAV) sviluppato a partire dalle tecniche viste in laboratorio ([DFB_Lab02_AnomalyDetection.ipynb](file:///Users/andreamasiero/Documents/DFB_Lab02_AnomalyDetection.ipynb)) e applicato ai dataset `data/` e `dataset-2/`.

---

## 1. Consegna e Obiettivi

> **Consegna:**  
> *Given a dataset (images/audio files/network traces), build an anomaly detection strategy. You can design an autoencoder that maps the input data into a latent feature space (and then, design an anomaly detection mechanism that identity/classify the non-nominal values) or apply the techniques studied in the lab directly on the features/data. AD can be performed using classical ML solutions or DL-based approaches.*

In sintesi, puoi seguire **due strategie complementari** (e confrontarle sperimentalmente):
1. **Approccio ML classico (dal Lab 02) sulle feature dei sensori:** `One-Class SVM`, `Isolation Forest` e `Local Outlier Factor` addestrati esclusivamente sui dati nominali (`labels == 0`).
2. **Approccio basato su Autoencoder (ML/DL):**
   - **Opzione A (Lab 02):** `MLPRegressor` addestrato a ricostruire i campioni nominali usando l'errore di ricostruzione (MSE) come *anomaly score*.
   - **Opzione B (Spazio latente + Detector):** Autoencoder simmetrico (`Encoder → Bottleneck z → Decoder`, ad es. in PyTorch) per mappare i dati in uno **spazio latente** $z$, applicando poi sia il rilevamento via errore di ricostruzione sia un detector classico (OC-SVM / Isolation Forest / LOF / distanza di Mahalanobis) direttamente sulle feature latenti $z$.
3. **Estensione opzionale:** oltre alla rilevazione binaria (*nominale vs anomalia*), analizzare quali tipi di guasto vengono intercettati meglio e, se utile, aggiungere un secondo stadio di classificazione multi-classe sulle anomalie rilevate.

---

## 2. Struttura Attuale del Repository e dei Dataset

### Struttura delle cartelle
- [main.py](file:///Users/andreamasiero/Documents/UNIPD/Magistrale/Digitale_Forensics/Prog/AnomalyDetectionSystem/main.py) — bozza iniziale con caricamento di `Fusion_Data.csv`, pulizia base e mappatura delle etichette.
- [config/config.yaml](file:///Users/andreamasiero/Documents/UNIPD/Magistrale/Digitale_Forensics/Prog/AnomalyDetectionSystem/config/config.yaml) — file di configurazione (attualmente vuoto) per path, seed, iperparametri e feature.
- [src/](file:///Users/andreamasiero/Documents/UNIPD/Magistrale/Digitale_Forensics/Prog/AnomalyDetectionSystem/src/__init__.py) — pacchetto Python in cui organizzare i moduli del progetto.
- `notebooks/` — notebook esplorativi (EDA, prototipazione grafici).
- `results/` — output finali (metriche, tabelle comparative, curve ROC/PR, confusion matrix).
- [requirements.txt](file:///Users/andreamasiero/Documents/UNIPD/Magistrale/Digitale_Forensics/Prog/AnomalyDetectionSystem/requirements.txt) e `venv/` — ambiente virtuale Python con `numpy==2.1.1`, `pandas==2.2.2`, `scikit-learn==1.5.1`, `scipy==1.14.1`, `matplotlib==3.9.2`, `PyYAML==6.0.2`, `jupyter==1.1.1`.

### Analisi dei dataset disponibili

#### A. `data/Fusion_Data.csv`
- **Dimensioni:** 12.253 righe × 19 colonne, nessun valore mancante (`NaN`) e nessun duplicato sulle feature.
- **Colonne:** `timestamp`, 17 feature numeriche provenienti da 3 sottosistemi (`ATT`: `DesRoll`, `Roll`, `DesPitch`, `Pitch`, `DesYaw`, `Yaw`, `ErrRP`, `ErrYaw`; `MAG`: `MagX`, `MagY`, `MagZ`; `IMU`: `abGyrX`, `abGyrY`, `abGyrZ`, `abAccX`, `abAccY`, `abAccZ`) e la colonna target `labels`.
- **Distribuzione classi (`labels`):**
  - `0` — Stato normale (nominale): **6.567** campioni (~53,6%)
  - `1` — Anomalia GPS: **1.823** campioni
  - `2` — Anomalia accelerometro: **1.863** campioni
  - `3` — Anomalia motore (engine): **1.449** campioni
  - `4` — Anomalia radiocomando (RC): **551** campioni
  - *(Totale anomalie: **5.686** campioni)*

#### B. `dataset-2/`
Contiene i log grezzi suddivisi per singolo sottosistema ArduPilot (con etichette `0..4`):
- `ATT/ALL_FAIL_LOG_ATT.csv` (4.900 righe) — assetto desiderato vs reale (`DesRoll`, `Roll`, `ErrRP`, ecc.)
- `BARO/ALL_FAIL_LOG_BARO.csv` (4.900 righe) — barometro (`Alt`, `Press`, `CRt`, `GndTemp`, ecc.)
- `BAT/ALL_FAIL_LOG_BAT_0.csv` (4.900 righe) — batteria (`Volt`, `Curr`, `CurrTot`, `Temp`, ecc.)
- `CTUN/ALL_FAIL_LOG_CTUN.csv` (4.900 righe) — throttle e altitudine (`ThI`, `ThO`, `Alt`, `BAlt`, ecc.)
- `GPS/ALL_FAIL_LOG_GPS_0.csv` (2.450 righe) — posizione e satelliti (`NSats`, `HDop`, `Lat`, `Lng`, `Alt`, `Spd`, ecc.)
- `IMU/ALL_FAIL_LOG_IMU_0_Random.csv` (21.597 righe) — giroscopio e accelerometro ad alta frequenza (`abGyr*`, `abAcc*`, `abT`, ecc.)
- `MAG/ALL_FAIL_LOG_MAG_0.csv` (4.900 righe) — magnetometro (`MagX/Y/Z`, `OfsX/Y/Z`, ecc.)
- `MOTB/ALL_FAIL_LOG_MOTB.csv` (4.900 righe) — limiti motore/batteria (`LiftMax`, `BatVolt`, `BatRes`, `ThLimit`)
- `PSCD/ALL_FAIL_LOG_PSCD.csv` (4.817 righe) — controllore posizione verticale (`TPD`, `PD`, `TVD`, `VD`, ecc.)
- `RATE/ALL_FAIL_LOG_RATE.csv` (4.900 righe) — rate di controllo (`RDes`, `R`, `Rout`, `PDes`, `P`, `POut`, ecc.)
- `VIBE/ALL_FAIL_LOG_VIBE_0_Random.csv` (4.900 righe) — vibrazioni (`VibeX`, `VibeY`, `VibeZ`, `Clip`)
- `XKF1/ALL_FAIL_LOG_XKF1_0_Random.csv` (4.900 righe) — stime EKF (`Roll`, `Pitch`, `Yaw`, `VN/VE/VD`, `PN/PE/PD`, `GX/GY/GZ`, ecc.)
- `AddNum/` — versioni estese/aumentate per `GPS` (4.319 righe), `IMU` (21.597 righe), `RATE` (8.638 righe) e `VIBE` (8.638 righe).

> [!WARNING]
> **Attenzione alle differenze critiche rispetto al Lab 02 e alle anomalie nei CSV:**
> 1. **Valori negativi nei sensori:** nel Lab 02 (traffico di rete CIC-IDS2017) si scartavano le righe negative (`ge(0)`) e si applicava `np.log1p(X)` prima dell'Autoencoder. In `Fusion_Data.csv`, **tutte le 12.253 righe** contengono almeno una feature negativa (es. `abAccZ ≈ -9.81`). **Non** applicare il filtro `ge(0)` e **non** applicare `np.log1p` su valori negativi (produrrebbe `NaN` o errori)! Usa invece `StandardScaler` o `RobustScaler`.
> 2. **Inconsistenze di schema in `dataset-2/`:**
>    - `ATT/ALL_FAIL_LOG_ATT.csv` chiama la colonna target `lables` (refuso) anziché `labels`.
>    - `VIBE/ALL_FAIL_LOG_VIBE_0_Random.csv` contiene una colonna duplicata `labels.1`.
>    - `IMU` usa `abTimeUS` invece di `TimeUS`; `RATE` usa `LineNO` invece di `LineNo`.
> 3. **Copertura dei guasti:** `Fusion_Data.csv` include solo `ATT + MAG + IMU`, mentre `dataset-2/` contiene anche `GPS`, `MOTB`, `BAT`, `BARO`, `RC/RATE/CTUN`, che sono direttamente collegati alle anomalie `1` (GPS), `3` (motore) e `4` (RC).

---

## 3. Guida Passo-Passo allo Sviluppo

### Step 0 — Setup dell'ambiente e organizzazione modulare
1. Attiva l'ambiente virtuale e verifica le dipendenze:
   ```bash
   source venv/bin/activate
   pip list
   ```
   Se intendi costruire anche un Autoencoder in PyTorch (oltre a `MLPRegressor` già incluso in `scikit-learn`), installa `torch` (e `seaborn` se desideri grafici aggiuntivi) e aggiorna `requirements.txt`.
2. Organizza il codice in `src/` separando le responsabilità invece di lasciare tutto in un unico script:
   - `config/config.yaml`: path dei dataset, `seed: 42`, lista feature, parametri dei modelli, quantile per la soglia.
   - `src/data_loader.py`: caricamento unificato di `Fusion_Data.csv` e dei file di `dataset-2/`.
   - `src/preprocessing.py`: pulizia, creazione label binaria `is_anomaly`, splitting train/val/test, scaling.
   - `src/models.py`: wrapper per `OCSVM`, `IsolationForest`, `LOF`, `MLPRegressor` Autoencoder e (opzionale) Autoencoder PyTorch + detector nello spazio latente.
   - `src/evaluation.py`: calcolo soglia, metriche (ROC-AUC, PR-AUC, F1, Recall per classe di anomalia), grafici.
   - `main.py`: pipeline end-to-end orchestrata da configurazione.

---

### Step 1 — Caricamento, Pulizia e Normalizzazione Schema
Parti innanzitutto da `data/Fusion_Data.csv` per mettere in piedi rapidamente la pipeline completa (come già abbozzato in `main.py`), poi estendila a `dataset-2/`.

Cosa implementare nel loader/preprocessor:
1. **Normalizzazione colonne:**
   - `df.columns = df.columns.str.strip()`
   - Rinomina `lables` → `labels`; elimina eventuali colonne duplicate come `labels.1`.
   - Rimuovi colonne identificative/temporali dalle feature di input (`timestamp`, `LineNo`, `LineNO`, `TimeUS`, `abTimeUS`), conservando però il timestamp separatamente se vuoi fare split temporali o allineamenti tra sensori.
2. **Pulizia valori invalidi e duplicati:**
   - Converti in numerico con `pd.to_numeric(..., errors="coerce")`, sostituisci `±inf` con `NaN` ed esegui `dropna()`.
   - Rimuovi eventuali duplicati esatti sui vettori di feature (`drop_duplicates(subset=feature_cols, keep=False)` come nel Lab 02) per evitare leakage tra train, validation e test.
3. **Etichetta binaria + tracciamento multi-classe:**
   - Crea `is_anomaly = (df["labels"] != 0).astype(int)` (`0` = nominale, `1` = anomalia).
   - **Conserva** anche il vettore originale `y_multiclass = df["labels"]` per i set di validation e test: ti servirà nello Step 3 e Step 6 per capire *quali* guasti (GPS, Accelerometro, Motore, RC) ciascun modello riesce a rilevare.

---

### Step 2 — Exploratory Data Analysis (EDA) in `notebooks/`
Crea un notebook `notebooks/01_eda.ipynb` prima di addestrare i modelli:
1. Ispeziona distribuzione di ogni classe (`0..4`), range min/max, media, deviazione standard e presenza di outlier estremi nei dati nominali.
2. Visualizza istogrammi/boxplot delle feature per classe `0` vs classi `1, 2, 3, 4` per capire quali sensori discriminano meglio ciascuna anomalia.
3. Analizza l'andamento temporale di `labels` lungo `timestamp` (in `Fusion_Data.csv`) e `TimeUS` (in `dataset-2/`): verifica se i guasti appaiono a blocchi continui nel tempo o mescolati.
4. Controlla la matrice di correlazione tra feature (es. `Roll` vs `DesRoll`, `ErrRP`) per valutare l'eventuale aggiunta di feature derivate fisicamente significative (es. errori di inseguimento `Roll - DesRoll`, norma accelerazione $\sqrt{a_x^2 + a_y^2 + a_z^2}$, norma giroscopio, norma magnetometro).

---

### Step 3 — Strategia di Data Splitting (Zero Leakage)
Come nel Lab 02, l'Anomaly Detection semi-supervisionata/unsupervised richiede una separazione rigorosa:

1. **Regola fondamentale:** il **Training set** deve contenere **solo campioni nominali** (`is_anomaly == 0`).
2. **Suddivisione consigliata (strategia Lab 02):**
   - **Nominali (`is_anomaly == 0`):** es. 60%–70% in `Train`, 15%–20% in `Validation`, 15%–20% in `Test`.
   - **Anomalie (`is_anomaly == 1`):** 0% in `Train`, 50% in `Validation` (stratificato per `labels` `1..4`), 50% in `Test` (stratificato per `labels` `1..4`).
3. **Due modalità di split da valutare:**
   - **Split i.i.d. stratificato** (`train_test_split` con `SEED = 42`), analogo al Lab 02.
   - **Split per blocchi temporali (Time-aware split):** poiché i log di volo sono campionati nel tempo, campioni consecutivi possono essere molto simili; testare anche uno split temporale rende la valutazione molto più solida e realistica dal punto di vista forense/ingegneristico.
4. **Regola anti-leakage:** fitta `StandardScaler` (o `RobustScaler`) **solo** su `X_train` (e usalo via `Pipeline` dentro `GridSearchCV`), mai sull'intero dataset.

---

### Step 4 — Metriche, Convenzione degli Score e Scelta della Soglia
Replica e migliora le helper function della Sezione 4 del Lab 02:

1. **Convenzione univoca degli anomaly score:**
   - Nei detector `scikit-learn` (`OneClassSVM`, `IsolationForest`, `LocalOutlierFactor`), valori più bassi/negativi indicano maggiore anomalia: usa `-estimator.score_samples(X)` o `-estimator.decision_function(X)` così che **score più alto = più anomalo**.
   - Negli Autoencoder: `score = np.mean((X_scaled - X_recon) ** 2, axis=1)` (MSE per campione).
2. **Scelta della soglia (`threshold`) sul Validation set:**
   - Metodo Lab 02 (quantile sui soli nominali di validazione):
     ```python
     threshold = np.quantile(val_scores[y_val == 0], quantile, method="higher")
     ```
     Testa diversi quantili (es. `0.95`, `0.98`, `0.99`), perché in `Fusion_Data.csv` la proporzione di anomalie è molto più alta rispetto al Lab 02 (~46% vs ~0,8%).
   - Metodo alternativo guidato da validazione: ottimizzare la soglia massimizzando l'F1-score o Youden's J (`TPR - FPR`) sul validation set.
3. **Metriche di valutazione sul Test set:**
   - **Threshold-independent:** `ROC-AUC` e `Average Precision (PR-AUC)`.
   - **Threshold-dependent:** `Precision`, `Recall`, `F1-score`, `Confusion Matrix`.
   - **Analisi per tipo di anomalia (molto valorizzata):** calcola il *Detection Rate (Recall)* separatamente per `labels == 1` (GPS), `2` (Accelerometro), `3` (Motore) e `4` (RC).

---

### Step 5 — Implementazione Modelli ML Classici (Baseline dal Lab 02)
Implementa e confronta i 3 modelli del laboratorio su `Fusion_Data.csv` (con `PredefinedSplit` + `GridSearchCV` su `X_train` + `X_val` per massimizzare `roc_auc_score`):

1. **One-Class SVM (`Pipeline([StandardScaler(), OneClassSVM(kernel='rbf')])`):**
   - Griglia iperparametri di partenza: `nu` in `[0.01, 0.05, 0.1, 0.2]`, `gamma` in `['scale', 'auto', 0.01, 0.1]`.
   - *Nota:* sui 12k campioni di `Fusion_Data.csv` è veloce; se usi file molto grandi di `dataset-2`, valuta il tempo di calcolo o `SGDOneClassSVM`.
2. **Isolation Forest (`IsolationForest(random_state=SEED)`):**
   - Griglia iperparametri: `n_estimators` in `[100, 200, 300]`, `max_samples` in `[128, 256, 512, 'auto']`, `max_features` in `[0.5, 0.8, 1.0]`.
3. **Local Outlier Factor (`Pipeline([StandardScaler(), LocalOutlierFactor(novelty=True)])`):**
   - Ricorda `novelty=True` (addestramento su `X_train` solo nominale, inferenza su `val`/`test`).
   - Griglia iperparametri: `n_neighbors` in `[10, 20, 35, 50]`, `p` in `[1, 2]`.

Salva per ciascun modello i parametri ottimi, i tempi di addestramento/inferenza e i plot ROC + Confusion Matrix in `results/`.

---

### Step 6 — Strategia Autoencoder & Spazio Latente (Core della Consegna)
Qui puoi coprire in modo completo la richiesta della consegna:

#### A. Autoencoder rapido con `scikit-learn` (dal Lab 02, Sezione 9)
- Applica `StandardScaler` (**senza** `np.log1p`) su `X_train`, `X_val`, `X_test`.
- Usa `MLPRegressor(hidden_layer_sizes=(12, 6, 12), activation='tanh', early_stopping=True, random_state=SEED)` addestrato con `fit(X_train_scaled, X_train_scaled)`.
- Calcola l'errore di ricostruzione MSE e valuta ROC-AUC, PR-AUC, F1 e Confusion Matrix.

#### B. Vero Autoencoder con Spazio Latente (PyTorch — consigliato)
Un `MLPRegressor` non espone direttamente in modo comodo il vettore latente intermedio $z$ come fa un modello modulare in PyTorch:
1. **Architettura (esempio per 17 feature di `Fusion_Data.csv`):**
   - `Encoder`: `17 → 12 (ReLU/LeakyReLU + BatchNorm/Dropout opzionale) → 8 → latent_dim` (es. `latent_dim` = `4` o `6`).
   - `Decoder`: `latent_dim → 8 → 12 → 17` (attivazione lineare finale, perché le feature standardizzate assumono valori positivi e negativi).
2. **Training:** loss `MSELoss` (o `SmoothL1Loss`) ottimizzata con `Adam`, solo su `X_train_scaled`, con *early stopping* sulla reconstruction loss dei soli campioni nominali di validazione (`X_val[y_val == 0]`).
3. **Tre meccanismi di Anomaly Detection da confrontare:**
   - **AE-Recon:** usa direttamente l'errore di ricostruzione $\|x - \hat{x}\|_2^2$ come anomaly score.
   - **AE-Latent + Detector classico (fedele alla consegna):** estrai $z = \text{Encoder}(x)$ per train, val e test, e addestra `OneClassSVM`, `IsolationForest` o `LOF` nello spazio latente $z$.
   - **AE-Hybrid:** combina (previa normalizzazione) errore di ricostruzione + distanza nello spazio latente (es. distanza di Mahalanobis o LOF score su $z$).
4. **Visualizzazione qualitativa:** proietta lo spazio latente (se `latent_dim == 2` direttamente, altrimenti con PCA/t-SNE sul test set) colorando per `labels` `0..4` per mostrare nel report come l'autoencoder separa lo stato nominale dai diversi guasti.

---

### Step 7 — Sfruttare `dataset-2/` (Analisi Multi-Sensore e Fusione)
Dopo aver consolidato i risultati su `data/Fusion_Data.csv`, usa `dataset-2/` per arricchire in modo significativo il progetto:

1. **Benchmark per singolo sottosistema:**
   - Esegui la migliore pipeline (es. `IsolationForest`, `OCSVM`, `Autoencoder`) sui singoli log di `dataset-2/` (`GPS`, `BAT`, `MOTB`, `BARO`, `VIBE`, `RATE`, `CTUN`, `ATT`, `IMU`, `MAG`, `PSCD`, `XKF1`).
   - Obiettivo: verificare quale sottosistema individua ciascuna anomalia (`1`: GPS, `2`: Accelerometro, `3`: Motore, `4`: RC). Ad esempio, i guasti GPS/Motore che possono essere deboli in `Fusion_Data.csv` (che non ha GPS né MOTB) diventano molto più evidenti nei rispettivi log dedicati!
2. **Fusione multi-sensore (`TimeUS` alignment):**
   - Poiché i log in `dataset-2/` hanno frequenze diverse (da 2.450 righe per `GPS` a 21.597 per `IMU`), ordina per `TimeUS` (rinominando `abTimeUS` → `TimeUS` in `IMU`) e allinea i sottosistemi con `pd.merge_asof(..., on="TimeUS", direction="nearest")` rispetto a un log di riferimento (es. `ATT` o `GPS`), oppure aggrega su finestre temporali fisse (media, deviazione standard, min, max) per catturare anche anomalie temporali/dinamiche.
3. **Test di robustezza su `dataset-2/AddNum/`:**
   - Confronta le prestazioni ottenute sui file standard (`GPS`, `IMU`, `RATE`, `VIBE`) rispetto ai corrispondenti file in `AddNum/` per valutare la sensibilità dei modelli al rumore/perturbazioni.
4. **Classificazione delle anomalie rilevate (opzionale ma completa la consegna):**
   - Sui campioni classificati come anomali dal detector (`is_anomaly == 1`), addestra un classificatore multi-classe leggero (`RandomForestClassifier` o MLP sulle feature originali o sullo spazio latente $z$) per distinguere tra `1: GPS`, `2: Accelerometro`, `3: Motore`, `4: RC`.

---

### Step 8 — Confronto Finale, Riproducibilità e Consegna
1. **Tabella riassuntiva in `results/summary.csv`:** raccogli per ogni coppia `(Dataset, Modello)`:
   `ROC-AUC`, `PR-AUC`, `F1-score`, `Precision`, `Recall`, `Recall_GPS (1)`, `Recall_Acc (2)`, `Recall_Engine (3)`, `Recall_RC (4)`.
2. **Grafici da esportare in `results/`:**
   - Curve ROC sovrapposte di tutti i modelli sullo stesso test set.
   - Curve Precision-Recall sovrapposte.
   - Confusion matrix normalizzate dei modelli migliori.
   - Distribuzione degli anomaly score (nominali vs anomalie) con la linea della soglia scelta.
   - Scatter plot dello spazio latente dell'Autoencoder.
3. **Verifica finale riproducibilità:**
   - Esegui `python main.py` da zero dentro `venv` e assicurati che generi automaticamente metriche e figure in `results/` usando i parametri di `config/config.yaml` e `SEED = 42`.
