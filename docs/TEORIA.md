# Teoria del progetto: Anomaly Detection su voli UAV

Appunti per ripassare i concetti usati finora (split casuale e temporale, modelli, metriche, ricerca degli iperparametri, analisi dei dati). Ogni sezione dice **cos'è**, **perché serve** e **dove sta nel codice**.

---

## Indice

1. [L'idea generale](#1-lidea-generale)
2. [I dati](#2-i-dati)
3. [Lo split: train, validation, test](#3-lo-split-train-validation-test)
4. [Lo scaling](#4-lo-scaling)
5. [Lo score di anomalia](#5-lo-score-di-anomalia)
6. [I modelli](#6-i-modelli)
7. [La soglia e il quantile](#7-la-soglia-e-il-quantile)
8. [Le metriche](#8-le-metriche)
9. [Le curve ROC e PR](#9-le-curve-roc-e-pr)
10. [I grafici prodotti](#10-i-grafici-prodotti)
11. [La ricerca degli iperparametri](#11-la-ricerca-degli-iperparametri)
12. [Risultati](#12-risultati)
13. [Il difetto nei dati](#13-il-difetto-nei-dati)
14. [dataset-2: controllo dei dati e fusione](#14-dataset-2-controllo-dei-dati-e-fusione)
15. [Risultati di dataset-2 e confronto](#15-risultati-di-dataset-2-e-confronto)
16. [Glossario](#16-glossario)

---

## 1. L'idea generale

Il modello **studia solo voli normali**. Poi, davanti a dati nuovi, segnala ciò che **non somiglia** a quello che ha imparato.

```
 voli NORMALI ──► [ modello impara ] ──► "so com'è un volo normale"
                                                │
 dati NUOVI ──────────────────────────────────► score ──► score > soglia ?
                                                            │
                                               sì: ALLARME  │  no: tutto ok
```

Si chiama **anomaly detection semi-supervisionata**: le label servono solo per **valutare** il modello, non per addestrarlo.

**Perché così?** Nella realtà i guasti sono rari e di tipi imprevedibili: non si possono raccogliere esempi di tutti. I voli normali, invece, sono tanti.

---

## 2. I dati

`data/Fusion_Data.csv`: **12.253 righe**, ognuna è una "fotografia" del drone in un istante.

| Parte | Cosa contiene |
|---|---|
| **Feature** (`X`) | 17 misure dei sensori: assetto (ATT), magnetometro (MAG), giroscopio e accelerometro (IMU) |
| **Label** (`y`) | 0 = normale, 1 = GPS, 2 = accelerometro, 3 = motore, 4 = radiocomando (RC) |
| **Timestamp** | l'istante della misura (non è una feature) |

Le label diventano **binarie** con `make_binary_labels`:

```
label 0         ──►  0  (normale)
label 1,2,3,4   ──►  1  (anomalia)
```

Le label originali 0–4 si conservano per capire **quali** guasti il modello trova.

> **Da sapere:** `MagY = MagZ` e `ErrRP = ErrYaw` in tutte le righe, quindi le feature davvero diverse sono 15.

> ⚠️ In questo file i dati dell'IMU **non sono allineati nel tempo** con gli altri: vedi la [sezione 13](#13-il-difetto-nei-dati).

📁 `src/data_loader.py` → `load_dataset` · `src/preprocessing.py` → `make_binary_labels`

---

## 3. Lo split: train, validation, test

Come preparare un esame:

| Set | Contenuto | Righe | Analogia |
|---|---|---|---|
| **Train** | solo normali | 4.596 | studiare |
| **Validation** | normali + metà guasti | 3.828 | simulazione d'esame: qui si **scelgono** soglia e impostazioni |
| **Test** | normali + altra metà guasti | 3.829 | esame vero: qui si **misura** e basta |

```
NORMALI (6.567)
   ├── 70% ─────────────────► TRAIN (4.596)
   └── 30% ─┬── metà ───────► VALIDATION (985 normali)
            └── metà ───────► TEST       (986 normali)

GUASTI (5.686)          ← mai nel train
   ├── metà ────────────────► VALIDATION (2.843 guasti)
   └── metà ────────────────► TEST       (2.843 guasti)
```

**Regola d'oro, niente data leakage:** nessuna riga sta in due set, e nessuna decisione si prende guardando il test. Altrimenti è come vedere le domande prima dell'esame.

Lo schema è lo stesso per i due tipi di split. Cambia **quali** righe finiscono in ogni gruppo.

### Split casuale (`split_data`, come nel Lab 02)

Mescola le righe e le divide. Usa tre `train_test_split` perché la funzione divide **solo in due**, e `stratify` per dividere **ogni tipo** di guasto a metà.

**Il problema:** due righe consecutive sono quasi identiche. Se una va nel train e l'altra nel test, il modello ha già visto la risposta.

```
riga   secondo   Roll   Pitch   Yaw     gruppo
302    25.46     0.04   0.03    2.870   train
303    25.46     0.04   0.03    2.870   test     ← quasi una copia della 302
```

### Split temporale (`split_data_temporal`)

Il volo è fatto di **8 blocchi** in sequenza:

```
normale → GPS → normale → accelerometro → normale → motore → normale → RC
```

Ogni blocco si **taglia in ordine di tempo**, senza mescolare:

```
blocco NORMALE   |████ primo 70% ████|█ 15% █|█ 15% █|
                        train           val     test

blocco GUASTO    |██ prima metà ██|█ seconda metà █|
                        val              test
```

Validation e test contengono solo momenti **successivi** a quelli studiati: è più vicino all'uso reale. Righe: 4.595 / 3.826 / 3.832.

> Il confronto è tra split con quasi lo stesso numero di righe, quindi la differenza nei risultati dipende da **come** si divide, non da quanto si addestra.

📁 `src/preprocessing.py` → `split_data`, `split_data_temporal`

---

## 4. Lo scaling

Le feature hanno scale diversissime:

```
MagX   │■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■│  da -468 a 443
ErrRP  │■│                                da 0 a 0.94
```

Senza correzione, i modelli che **misurano distanze** (OneClassSVM, LOF) guarderebbero solo `MagX`.

Lo **StandardScaler** trasforma ogni colonna così:

```
valore nuovo = (valore − media) / deviazione standard
```

Dopo, nel train, ogni colonna ha **media 0** e **deviazione standard 1**.

| Operazione | Su quali dati |
|---|---|
| `fit` (calcola media e dev. std) | **solo train** |
| `transform` (applica la formula) | train, validation, test |

La **Pipeline** (scaler → modello) garantisce che `fit` veda solo il train.

📁 `src/preprocessing.py` → `make_scaler` · `src/models.py`

---

## 5. Lo score di anomalia

Ogni modello dà a ogni riga un **voto di stranezza**. Convenzione unica in tutto il progetto:

```
score ALTO  = più anomalo
score BASSO = più normale
```

scikit-learn fa il contrario, per questo `anomaly_scores` mette un **meno** davanti a `score_samples`.

Ogni modello ha la **sua scala** (Isolation Forest ~0.4–0.7, OneClassSVM negativi, LOF da 1 in su). Conta solo l'**ordine**, ed è per questo che la soglia si ricalcola per ogni modello.

📁 `src/models.py` → `anomaly_scores`

---

## 6. I modelli

| Modello | Domanda che si fa | Visione |
|---|---|---|
| **Isolation Forest** | "quante domande servono per isolarti?" | globale |
| **OneClassSVM** | "sei fuori dal recinto dei voli normali?" | globale |
| **LOF** | "sei più solo dei tuoi vicini?" | **locale** |
| **Autoencoder** | "riesco a ricopiarti bene?" | globale |

I primi tre sono quelli del Lab 02. L'autoencoder è una **rete neurale**, la parte facoltativa della consegna.

### Isolation Forest

Divide i dati con domande casuali ("`Roll` > 12?") finché ogni riga resta sola.

```
riga STRANA:   poche domande  ──► isolata subito   ──► score alto
riga NORMALE:  tante domande  ──► in mezzo a simili ──► score basso
```

Ripete con tanti alberi (`n_estimators`) e fa la media. Parametri: `n_estimators`, `max_samples`.

### OneClassSVM

Disegna un **recinto** attorno ai voli normali del train.

```
         ×  ← fuori: anomalia
    ╭─────────────╮
    │  •  • •  •  │
    │ •  • •• •   │  ← dentro: normale
    ╰─────────────╯
```

- `kernel="rbf"`: il recinto può piegarsi e seguire la forma dei dati.
- `nu`: quota del train che può restare fuori dal recinto.
- `gamma`: quanto il recinto è sinuoso (troppo alto = impara a memoria, *overfitting*).

### LOF (Local Outlier Factor)

Confronta la **densità** di una riga con quella dei suoi vicini.

```
   • •• •
   •• A ••        A: affollato come i vicini  → normale
   • •• •
          × C     C: isolato, ma i suoi vicini sono affollati → ANOMALO
```

- `n_neighbors`: quanti vicini guardare.
- `novelty=True`: **obbligatorio** per dare score a dati nuovi (validation, test).

### Autoencoder

Impara a **ricopiare** le 17 misure facendole passare per una strettoia:

```
ingresso    strato 1    strato 2    strato 3    uscita
   17   ──►    32   ──►     8   ──►    32   ──►   17
 misure     combina     STRETTOIA   ricostruisce  copia
```

- Un **neurone** moltiplica i numeri che riceve per dei pesi, li somma e passa avanti il risultato. Addestrare la rete vuol dire trovare i pesi.
- Uno **strato** è un gruppo di neuroni che lavorano insieme. `[32, 8, 32]` sono i tre strati in mezzo; ingresso e uscita sono sempre 17.
- In 8 numeri non entra tutto, quindi la rete deve imparare le **regole** del volo normale. Su un dato che non le segue, la copia viene male.

```
score = errore di ricostruzione = media di (originale − copia)²

copia buona  ──► score basso ──► normale
copia brutta ──► score alto  ──► anomalia
```

**Nel codice:** la classe `Autoencoder` eredita da `MLPRegressor` e cambia due cose. `fit` usa `X` anche come risposta giusta, e `score_samples` restituisce l'errore con il **meno**, come gli altri modelli di scikit-learn.

- `hidden_layer_sizes`: la forma della rete.
- `alpha`: quanto la rete è frenata (più alto = regole più semplici).
- `random_state`: la rete parte da pesi **casuali**, quindi serve il seed per ottenere sempre lo stesso risultato.

📁 `src/models.py` → `make_isolation_forest`, `make_one_class_svm`, `make_lof`, `Autoencoder`, `make_autoencoder`

---

## 7. La soglia e il quantile

Lo score va trasformato in una decisione: **sopra la soglia → allarme**.

Il **quantile** è un valore che divide una lista ordinata: con 0.90, il 90% dei valori sta sotto.

```
score dei voli normali (validation), in ordine:
0.36 ............................................ 0.49 | ...... 0.66
└─────────── 90% sotto ───────────────────────────┘    └ 10% sopra ┘
                                                   ▲
                                           soglia = quantile 0.90
```

**Il quantile decide quanti falsi allarmi accetti:**

| Quantile | Falsi allarmi | Guasti trovati |
|---|---|---|
| 0.99 | ~1% | pochi |
| 0.95 | ~5% | di più |
| **0.90** (scelto) | **~10%** | quasi tutti GPS, accelerometro, motore |

Si calcola **solo sui normali** della **validation**: i guasti alzerebbero la soglia, e il test non si tocca.

**Perché 0.90:** oltre questo punto, abbassare la soglia aumenta i falsi allarmi senza trovare abbastanza guasti in più.

📁 `src/evaluation.py` → `choose_threshold` · `config/config.yaml` → `threshold_quantile`

---

## 8. Le metriche

### La matrice di confusione

Ogni riga finisce in una di quattro caselle:

|  | Allarme NO | Allarme SÌ |
|---|---|---|
| **È normale** | ✅ TN, vero negativo | ❌ FP, **falso allarme** |
| **È un guasto** | ❌ FN, **guasto perso** | ✅ TP, guasto trovato |

### Recall, precision, F1

```
             guasti trovati                       allarmi giusti
recall    = ─────────────────       precision = ─────────────────
             guasti totali                        allarmi totali

             "quanti ne trovo?"                   "quando suona, ha ragione?"
```

```
F1 = 2 × precision × recall / (precision + recall)     ← alta solo se lo sono ENTRAMBE
```

**Perché servono tutte e due:**

| Modello | Precision | Recall | F1 |
|---|---|---|---|
| Suona sempre | bassa | **1.0** | bassa |
| Suona quasi mai | **1.0** | bassa | bassa |
| Equilibrato | buona | buona | **alta** |

### Recall per tipo di guasto

`alarm_rate_by_class` calcola la quota di allarmi **per ogni label**:
- label 0 → quota di **falsi allarmi** (bassa è buona);
- label 1–4 → **recall** di quel guasto (alta è buona).

> ⚠️ **Attenzione alla precision:** nel validation e nel test i guasti sono il **74%**. Un modello che suona sempre ha già precision 0.74, quindi la precision va confrontata con 0.74, non con 0.

📁 `src/evaluation.py` → `compute_metrics`, `alarm_rate_by_class`

---

## 9. Le curve ROC e PR

### L'idea: la manopola della sensibilità

La soglia è una manopola. Una sola posizione dà un solo risultato; **la curva mostra tutte le posizioni insieme**.

### Come nasce la ROC (esempio con 10 righe)

Ordina le righe dalla più sospetta alla meno sospetta, poi abbassa la soglia una riga alla volta:
- la riga è un **guasto** → passo **in su**;
- la riga è **normale** → passo **a destra**.

```
riga:    J   I   H   G   F   E   D   C   B   A
verità:  g   g   g   N   g   N   g   N   N   N
passo:   ↑   ↑   ↑   →   ↑   →   ↑   →   →   →

recall
 1.0 |        ┌────────────
 0.8 |    ┌───┘
 0.6 |────┘
 0.4 |
 0.2 |
 0.0 └────┬───┬───┬───┬───┬──► falsi allarmi
      0  0.2 0.4 0.6 0.8  1
```

**AUC = area sotto la curva.** Qui 22 quadratini su 25 = **0.88**.

| Forma della ROC | Significato | AUC |
|---|---|---|
| Dritta all'angolo in alto a sinistra | modello perfetto | 1.0 |
| Sulla diagonale | tira a caso | 0.5 |

### Le due curve a confronto

| | ROC | PR |
|---|---|---|
| Asse orizzontale | falsi allarmi | recall |
| Asse verticale | recall | precision |
| Domanda | "quanto disturbo do?" | "posso fidarmi quando suona?" |
| Linea "caso" | diagonale | orizzontale a 0.74 |

**A cosa servono:**
1. **Confrontare modelli** senza dipendere dalla soglia: vince la curva più in alto.
2. **Controllare la soglia:** il punto nero dovrebbe stare sul "gomito", dove la curva smette di salire.

📁 `src/evaluation.py` → `plot_roc_pr`

---

## 10. I grafici prodotti

Ogni grafico segue le stesse quattro mosse di matplotlib:

```
1. fig, ax = plt.subplots()   crea foglio e riquadro
2. disegna dentro ax          ax.boxplot, ax.plot, ...
3. fig.savefig(percorso)      salva
4. plt.close(fig)             chiudi
```

| Grafico | Funzione | Cosa mostra |
|---|---|---|
| Matrice di confusione | `plot_confusion_matrix` | quanti falsi allarmi e guasti persi |
| Score per tipo (boxplot) | `plot_scores_by_class` | **quali** guasti stanno sopra o sotto la soglia |
| Curve ROC e PR | `plot_roc_pr` | qualità del modello su tutte le soglie |

### Come si legge un boxplot

```
     o      ← valori isolati
     ┬      ← baffo: fin dove arrivano i valori "normali" del gruppo
   ┌───┐
   ├───┤    ← mediana: metà sopra, metà sotto
   └───┘    ← la scatola contiene il 50% centrale
     ┴
- - - - -   ← soglia: sopra = allarme
```

`log_scale=True` (usato per LOF): l'asse va 1, 10, 100… così pochi valori enormi non schiacciano le scatole.

### Esempi (Isolation Forest, split temporale)

![Score per tipo](../results/temporale/if_scores_test.png)

![ROC e PR](../results/temporale/if_roc_pr_test.png)

---

## 11. La ricerca degli iperparametri

### Parametri e iperparametri

| | Chi li decide | Esempio |
|---|---|---|
| **Parametri** | il modello, durante l'addestramento | le domande degli alberi, il recinto di OneClassSVM |
| **Iperparametri** | **tu**, prima dell'addestramento | `n_neighbors`, `nu`, `gamma`, `max_samples` |

Come le impostazioni di una macchina fotografica: la foto la scatta la macchina, ma l'esposizione la scegli tu.

### L'idea: provare tutte le combinazioni

```
per ogni combinazione della griglia:
    1. addestra sul TRAIN        (solo voli normali)
    2. misura sulla VALIDATION   (ROC-AUC)
tieni la combinazione migliore
→ solo alla fine, una volta sola, misura sul TEST
```

Con due iperparametri si provano **tutte** le coppie:

```
          gamma →  scale  auto  0.01  0.1   1    10
nu  0.01           ●      ●     ●     ●     ●    ●
↓   0.05           ●      ●     ●     ●     ●    ●      4 × 6 = 24 prove
    0.1            ●      ●     ●     ●     ●    ●
    0.2            ●      ●     ●     ●     ●    ●
```

Se non conosci l'ordine di grandezza giusto, prova valori che crescono **×10** (0.01, 0.1, 1, 10).

### Gli strumenti

| Strumento | A cosa serve |
|---|---|
| `GridSearchCV` | prova in automatico tutte le combinazioni della griglia |
| `PredefinedSplit` | dice **quali righe sono train e quali validation** (altrimenti mescolerebbe a caso, e i guasti finirebbero nel train) |
| `roc_auc_scorer` | la metrica da massimizzare: ROC-AUC, perché **non dipende dalla soglia** |
| `refit=False` | evita che il modello migliore venga riaddestrato su train + validation, **guasti compresi** |

`PredefinedSplit` riceve un numero per ogni riga della tabella unita:

```
riga:    1   2  ... 4596 │ 4597 ... 8424
set:     train ......... │ validation ..
numero: -1  -1  ...  -1  │   0  ...   0       -1 = addestra · 0 = misura
```

Il nome dell'iperparametro si scrive con il nome del passo della Pipeline e **due trattini bassi**:

```
"model__n_neighbors"
  ↑     ↑
passo   iperparametro
```

Dopo la ricerca, il modello finale si crea così: `set_params(**migliore)` → `fit` **solo sul train** → poi soglia, metriche e grafici.

### Come scegliere: il numero più alto non basta

1. **Migliore al bordo della griglia → allarga la griglia** da quel lato.
2. **Differenze minime sono rumore:** se due impostazioni sono quasi uguali, scegli la più **semplice e robusta**.
3. **La ricerca vale quanto lo split:** se la validation contiene copie del train, vince chi impara a memoria.

### Le tre ricerche: casuale contro temporale

ROC-AUC sulla **validation** dell'impostazione scelta:

| Modello | Split casuale | Split temporale |
|---|---|---|
| Isolation Forest | `max_samples=2048` → 0.912 | `max_samples=2048` → 0.901 |
| OneClassSVM | `nu=0.05`, `gamma=1` → 0.977 | `nu=0.1`, `gamma=0.03` → 0.867 |
| LOF | `n_neighbors=5` → 0.957 | `n_neighbors=4000` → 0.905 |

- **Isolation Forest:** stessa scelta con entrambi gli split. Conta soprattutto `max_samples`, il numero di alberi quasi niente.
- **OneClassSVM:** con lo split casuale vinceva un recinto stretto (`gamma` alto), con quello temporale un recinto **morbido**.
- **LOF:** da 5 a 4.000 vicini, su 4.595 righe di train. Si confronta quasi con tutto il train, quindi perde la visione **locale** che era la sua idea.

Usando le impostazioni "casuali" sullo split temporale, LOF scende a 0.809 e OneClassSVM a 0.858.

> **La lezione principale:** lo split casuale premiava le impostazioni che imparano **a memoria**.

### La ricerca dell'autoencoder: il seed conta

Solo split temporale. Poiché la rete parte da pesi casuali, ogni combinazione è stata provata con **tre seed** e si è scelta la **media** migliore:

| Dataset | Scelta | Media | Min – max |
|---|---|---|---|
| Fusion_Data | `[32, 8, 32]`, `alpha=0.01` | 0.877 | 0.870 – 0.889 |
| dataset-2 | `[32, 8, 32]`, `alpha=0.01` | 0.852 | 0.839 – 0.859 |

**Perché non basta un seed:** su Fusion_Data la rete `[8]` con `alpha=1` va da 0.823 a 0.883 cambiando **solo** il seed. Con una prova sola poteva sembrare la migliore per fortuna.

📁 `src/models.py` → `tune_model`, `roc_auc_scorer` · `config/config.yaml` → `models`

---

## 12. Risultati

Test set di `Fusion_Data.csv`, quantile 0.90. Ogni modello usa gli iperparametri scelti sulla validation del **proprio** split.

### Split casuale (gonfiati)

| | Isolation Forest | OneClassSVM | LOF |
|---|---|---|---|
| Falsi allarmi | 11,5% | 12,3% | 7,2% |
| ROC-AUC | 0.904 | 0.972 | 0.964 |
| F1 | 0.930 | 0.967 | 0.939 |
| GPS | 100% | 99% | 99,1% |
| Accelerometro | 100% | 100% | 79,8% |
| Motore | 99,9% | 99,9% | 98,6% |
| RC | 0,7% | 79,3% | 78,9% |

### Split temporale (quelli da considerare)

| | Isolation Forest | OneClassSVM | LOF | Autoencoder |
|---|---|---|---|---|
| Falsi allarmi | 24,8% | 17,9% | 23,0% | 24,6% |
| ROC-AUC | 0.771 | 0.792 | 0.803 | 0.775 |
| PR-AUC | 0.853 | 0.901 | 0.892 | 0.856 |
| F1 | 0.908 | 0.913 | 0.906 | 0.673 |
| GPS | 100% | 100% | 100% | **4,9%** |
| Accelerometro | 99,8% | 96,5% | 97,5% | 97,1% |
| Motore | 100% | 100% | 100% | 85,1% |
| RC | 0% | 0% | 0% | 0% |

**Cosa ci dicono:**
- I tre modelli del laboratorio trovano quasi sempre GPS, accelerometro e motore, e sono **molto vicini** tra loro: non c'è un vincitore netto.
- L'**autoencoder** perde quasi tutti i guasti GPS alla soglia scelta, e l'F1 scende a 0.673. La ROC-AUC resta simile agli altri perché non dipende da quella soglia.
- L'RC **non lo trova nessuno**. Il motivo è nella [sezione 13](#13-il-difetto-nei-dati).
- I falsi allarmi sono circa il **doppio** del 10% previsto: la soglia è stimata sulla validation, su dati nuovi non è garantita.

### Perché lo split casuale sembrava migliore

Le copie nel train rendevano facilissimi i voli **normali**, e questo abbassava la soglia:

```
CASUALE     normali con un gemello nel train → score bassissimi
            → soglia molto bassa → scatta per differenze minime → RC "trovato"

TEMPORALE   normali davvero nuovi → score un po' più alti
            → soglia più alta → l'RC resta sotto → 0%
```

Distanza tipica tra una riga normale di validation e la più simile nel train: **0.29** casuale, **0.72** temporale.

---

## 13. Il difetto nei dati

Cercando il motivo dei falsi allarmi nel test temporale, è emerso un problema in `Fusion_Data.csv`.

### L'indizio: un accelerometro bloccato

Per 63 secondi i tre assi valgono sempre circa **1.000002**. Un sensore funzionante non si comporta così.

```
secondo   196                      241            259
           |── sensore bloccato ────────────────────|
           |── label "normale" ─────|── label acc. ─|
                 1.345 righe           540 righe
```

Da quelle 1.345 righe viene la maggior parte dei falsi allarmi (223 su 245 per Isolation Forest). Molti sono probabilmente **allarmi giusti con la label sbagliata**. 686 di queste righe stanno nel train.

### La causa: sensori fuori sincrono

Il file unisce assetto, magnetometro e IMU. Confrontandolo con i log originali di `dataset-2/`, le righe dell'IMU risultano abbinate **per posizione**, non per orario. È come un film con i sottotitoli sfasati, e lo sfasamento cresce:

| Riga | Orario scritto | Orario vero dell'IMU | Sfasamento |
|---|---|---|---|
| 0 | 15 s | 15 s | 0 s |
| 4.208 | 172 s | 200 s | 28 s |
| 8.229 | 306 s | 361 s | 55 s |
| 12.252 | 440 s | 521 s | 81 s |

### Perché l'RC non si trova

Nelle righe con label "RC", assetto e magnetometro vengono da un momento di volo **normale**: nel log originale dell'assetto il guasto RC comincia al secondo 446, dopo la fine del file (440). Solo i dati dell'IMU vengono dal periodo del guasto.

### Cosa abbiamo deciso

`Fusion_Data.csv` **non si modifica**: è il dato fornito dal professore. Il difetto si documenta, e la stessa analisi si ripete su `dataset-2/`, unendo i sensori **per orario** (`pd.merge_asof`).

> **Limiti da dichiarare:** il difetto è emerso guardando il test, che dovrebbe servire solo a misurare. Inoltre c'è un solo blocco per ogni guasto, probabilmente da un solo volo: nessuno split garantisce i risultati su voli diversi.

---

## 14. dataset-2: controllo dei dati e fusione

In `dataset-2/` ogni sensore ha il suo file. Usiamo ATT, MAG e IMU, cioè le stesse 17 feature di `Fusion_Data.csv`, e li uniamo **per orario**.

```
file grezzi ──► controllo dei dati ──► filtro IMU ──► fusione per orario ──► split ──► modelli
                (con un LLM)
```

### Il controllo dei dati con un LLM

Prima della ricerca degli iperparametri e del test finale su `dataset-2`, i file sono stati fatti analizzare a un **LLM** (Claude). L'LLM ha segnalato una discrepanza nel file IMU, di cui abbiamo tenuto conto: **contiene due registrazioni diverse mescolate**.

Una segnalazione di un LLM può essere sbagliata, quindi conta che si possa **verificare sui dati**:

| Controllo | Risultato |
|---|---|
| Tempi ripetuti | 0 in ATT, 0 in MAG, **9.171** nell'IMU |
| Stesso istante, valori diversi | a 228,06 s ci sono due righe: `LineNo` 176642 e 150101 |
| Accordo tra giroscopio e `Yaw` (1 = perfetto) | **0,984** per la registrazione tenuta, 0,126 per l'altra |

### Il filtro

`LineNo` è la posizione della riga nel log originale. Nello stesso istante, le righe dello stesso log hanno un `LineNo` vicino:

```
1. per ogni riga dell'IMU stima il LineNo che ATT aveva in quell'istante   (np.interp)
2. tiene la riga solo se la distanza è minore di 200
```

Restano 12.259 righe su 21.597. Il filtro **non modifica nessun valore**, sceglie solo quali righe tenere. La soglia 200 non è ottimizzata: le righe giuste distano meno di 200, quasi tutte le altre più di 10.000.

### La fusione

`pd.merge_asof` abbina a ogni riga di ATT la riga di MAG e di IMU **più vicina nel tempo**. Risultato: 4.900 righe, con le label di ATT.

### Perché teniamo il filtro anche se i numeri scendono

Senza filtro, 3.577 righe su 4.900 prenderebbero un'IMU diversa. Isolation Forest, sul test:

| | ROC-AUC | Guasti motore trovati |
|---|---|---|
| Con filtro | 0.617 | 3% |
| Senza filtro (ricerca rifatta) | 0.658 | 57% |

Il guadagno è **finto**: nel test del guasto motore il drone è fermo, ma l'IMU dell'altra registrazione lo mostra in volo. Il modello segnalerebbe una contraddizione creata dall'unione, non il guasto. La scelta del filtro si basa sulla coerenza dei dati, non sul risultato.

> **Da dichiarare:** l'LLM è stato usato per il controllo di `dataset-2`. Il difetto di `Fusion_Data.csv` ([sezione 13](#13-il-difetto-nei-dati)) è emerso invece dopo i primi risultati.

📁 `src/data_loader.py` → `load_dataset_2`

---

## 15. Risultati di dataset-2 e confronto

Stesso metodo di `Fusion_Data.csv`: split temporale, iperparametri e soglia (quantile 0.90) scelti sulla validation, test usato solo per misurare. Righe: 1.705 train, 1.597 validation, 1.598 test.

### Iperparametri scelti

| Modello | Impostazione | ROC-AUC validation |
|---|---|---|
| Isolation Forest | `n_estimators=200`, `max_samples=512` | 0.887 |
| OneClassSVM | `nu=0.1`, `gamma=1` | 0.859 |
| LOF | `n_neighbors=3` | 0.865 |
| Autoencoder | `[32, 8, 32]`, `alpha=0.01` | 0.852 (media di 3 seed) |

- **OneClassSVM:** conta `gamma`; con `gamma=1`, cambiare `nu` non sposta quasi nulla.
- **LOF:** scelta **poco stabile**. I punteggi vanno su e giù (3 vicini: 0.865, 100: 0.751, 1.200: 0.850).

### Risultati sul test

| | Isolation Forest | OneClassSVM | LOF | Autoencoder |
|---|---|---|---|---|
| Falsi allarmi | 30,0% | 31,1% | 29,7% | 37,9% |
| ROC-AUC | 0.617 | 0.606 | 0.596 | 0.559 |
| PR-AUC (caso = 0.77) | 0.819 | 0.824 | 0.817 | 0.818 |
| F1 | 0.633 | 0.662 | 0.441 | 0.725 |
| GPS | 100% | 70,7% | 43,4% | 100% |
| Accelerometro | 100% | 97,4% | 72,3% | 100% |
| Motore | 2,9% | 61,0% | 8,7% | 67,6% |
| RC | 0% | 0,5% | 0,5% | 0,5% |

**L'autoencoder ha l'F1 più alto e la ROC-AUC più bassa.** Non è una contraddizione:
- l'**F1** guarda **una sola** soglia: il modello suona spesso, quindi trova più guasti, ma dà anche più falsi allarmi (37,9%);
- la **ROC-AUC** guarda **tutte** le soglie, e 0.559 è poco sopra il caso (0.5).

Quindi il modello più complesso **non dà un vantaggio chiaro** su quelli più semplici.

![Score per tipo, dataset-2](../results/dataset2/if_scores_test.png)

### Perché il test va molto peggio della validation

Lo split temporale mette nella validation la **prima metà** di ogni guasto e nel test la **seconda**. In questo volo le due metà sono diverse:

```
MOTORE   350 s          360 s          374 s              398 s
          │ si agita     │ fermo        │ fermo            │
          └──────── validation ─────────┴────── test ──────┘

RC       446 s          468 s          484 s              521 s
          │ inclinato    │ orizzontale  │ orizzontale, poi fermo
          └──────── validation ─────────┴────── test ──────┘
```

| Guasto (Isolation Forest) | Validation | Test |
|---|---|---|
| GPS | 71% | 100% |
| Accelerometro | 100% | 100% |
| Motore | 90% | 3% |
| RC | 55% | 0% |

- **Motore:** il drone si agita per circa 10 secondi, poi resta immobile, probabilmente perché è caduto. Nel test è solo fermo.
- **RC:** nel test il drone è quasi orizzontale o fermo, come in un momento tranquillo.
- **GPS:** all'inizio il volo cambia poco, poi l'inclinazione sale a circa 30° e il guasto diventa evidente.

> **La lezione principale:** i modelli riconoscono un **comportamento** insolito, non il guasto in sé. Se un drone guasto sta fermo, da questi sensori è difficile distinguerlo da uno normale: Isolation Forest e LOF lo perdono quasi sempre, OneClassSVM e l'autoencoder lo trovano solo in parte.

### Da dove vengono i falsi allarmi

L'accelerometro si blocca a **229 s**, ma la label "accelerometro" inizia a **241 s**. Le 110 righe normali del test in quell'intervallo hanno il sensore già bloccato, e spiegano la maggior parte dei falsi allarmi:

| | Isolation Forest | OneClassSVM | LOF | Autoencoder |
|---|---|---|---|---|
| Falsi allarmi | 110 | 114 | 109 | 139 |
| di cui con il sensore bloccato | **110** | **110** | **100** | **110** |

Sono probabilmente **allarmi giusti con la label in ritardo**: il modello nota il problema circa 12 secondi prima dell'etichetta.

### Confronto con Fusion_Data

Split temporale, test:

| | Fusion_Data | dataset-2 |
|---|---|---|
| Unione dei sensori | IMU abbinata **per posizione** | **per orario** |
| Righe | 12.253 | 4.900 |
| ROC-AUC (min–max dei quattro modelli) | 0.771 – 0.803 | 0.559 – 0.617 |
| F1 (min–max) | 0.673 – 0.913 | 0.441 – 0.725 |
| Falsi allarmi (min–max) | 17,9% – 24,8% | 29,7% – 37,9% |
| Motore | 85% – 100% | 3% – 68% |
| RC | 0% | 0% – 0,5% |

**I numeri più alti di `Fusion_Data.csv` non dimostrano che sia migliore.** Lì una riga può unire l'assetto di un istante e l'IMU di un altro, fino a 81 secondi di distanza ([sezione 13](#13-il-difetto-nei-dati)). In `dataset-2` ogni riga descrive un solo istante: il risultato è più basso, ma più **affidabile**.

In entrambi i casi il guasto RC non viene trovato e l'accelerometro bloccato genera falsi allarmi.

### Limiti

- C'è **un solo blocco per ogni guasto**, da un solo volo: i risultati potrebbero cambiare su voli diversi.
- Ogni riga è valutata **da sola**: il modello non sa cosa è successo prima. Usare finestre di tempo potrebbe aiutare a riconoscere un drone fermo *dopo* una caduta.
- L'autoencoder è stato misurato sul test con **un solo seed** (42): con un altro i numeri potrebbero spostarsi.
- Gli iperparametri **non sono stati cambiati** dopo aver visto il test.

📁 `main.py` → `run_dataset` · `config/config.yaml` → `models_dataset_2` · risultati in `results/dataset2/`

---

## 16. Glossario

| Termine | Significato |
|---|---|
| **Feature** | una misura in ingresso al modello (una colonna di `X`) |
| **Label** | la risposta giusta (0 normale, 1–4 tipo di guasto) |
| **Train / Validation / Test** | studio / simulazione / esame |
| **Data leakage** | usare informazioni del test (o della validation) dove non si dovrebbe |
| **Split casuale / temporale** | dividere mescolando le righe / tagliando in ordine di tempo |
| **Gemelli** | righe consecutive quasi identiche, finite una nel train e una nel test |
| **Scaling** | portare le feature su scale confrontabili |
| **Pipeline** | catena scaler → modello, addestrata insieme solo sul train |
| **Score** | voto di anomalia (alto = più anomalo) |
| **Soglia** | confine oltre cui scatta l'allarme |
| **Quantile** | valore sotto cui sta una certa quota di una lista ordinata |
| **TP / FP / FN / TN** | guasto trovato / falso allarme / guasto perso / normale corretto |
| **Recall** (= sensibilità, TPR) | quota di guasti trovati |
| **Precision** | quota di allarmi corretti |
| **F1** | combinazione di precision e recall |
| **ROC-AUC** | area sotto la curva ROC: 0.5 = caso, 1 = perfetto |
| **PR-AUC** | area sotto la curva PR: va confrontata con la quota di guasti (0.74) |
| **Overfitting** | il modello impara a memoria il train e non generalizza |
| **Iperparametro** | impostazione scelta prima dell'addestramento (es. `n_neighbors`, `nu`) |
| **Griglia** | l'elenco dei valori da provare per ogni iperparametro |
| **GridSearchCV** | prova tutte le combinazioni della griglia e dà un punteggio a ciascuna |
| **PredefinedSplit** | divisione train / validation decisa da noi, non a caso |
| **Autoencoder** | rete che impara a ricopiare i dati normali; l'errore della copia è lo score |
| **Strato / neurone** | gruppo di neuroni che lavorano insieme / unità che fa una somma pesata |
| **Seed** | numero che fissa il caso, per ottenere sempre lo stesso risultato |
| **LLM** | modello linguistico di grandi dimensioni, qui usato per controllare i dati |
| **LineNo** | posizione di una riga nel log originale del drone |
| **refit** | riaddestrare il migliore su tutti i dati: da disattivare (`refit=False`) |
| **Vettori di supporto** | le righe del train su cui OneClassSVM appoggia il recinto: tante = rischio overfitting |
