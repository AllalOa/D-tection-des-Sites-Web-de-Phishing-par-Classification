# Méthodologie Machine Learning — PROJ-IASD01

## 1. Jeu de données et prétraitement
- **Source** : PhiUSIIL Phishing URL Dataset (UCI ID 967) — `235 795` lignes brutes, `56` colonnes (`235 370` après suppression de `425` doublons exacts sur `URL`, `0` valeur manquante).
- **Classes** : `100 520` phishing (`42,71 %`) vs `134 850` légitimes (`57,29 %`).
- **Partitionnement étanche** : `GroupShuffleSplit` groupé par `Host` (`219 094` hôtes distincts) : `188 492` lignes d'entraînement / `46 878` lignes de test (`19 826` phishing, `27 052` légitimes), `0` hôte commun entre train et test.
- **Validation croisée** : `GroupKFold(n_splits=5)` sur l'ensemble d'entraînement, garantissant $K \ge 5$ et aucune fuite inter-hôtes entre plis.
- **Prétraitement (`src/preprocessing.py`)** : `ColumnTransformer` sans fuite appliquant `np.log1p` sur les descripteurs de comptage à asymétrie positive (`skewness > 2`, ex. `URLLength`: `53,35`), normalisation `StandardScaler` pour les modèles linéaires/SVM/KNN, et encodage ordinal sans fuite pour `TLD` dans `A`/`B`. **Aucun modèle Deep Learning ni LLM** n'est utilisé.

## 2. Protocoles expérimentaux A, B, B′, C et D

| Protocole | Variables | Besoin réseau | Meilleur modèle scellé | PR-AUC Test | ROC-AUC Test | F1 Test |
|---|---|---|---|---:|---:|---:|
| **Exp. A** | 50 numériques + TLD | Oui (HTML) | RandomForest | `1.0000` | `1.0000` | `1.0000` |
| **Exp. B** | 44 (sans 6 dérivées) + TLD | Oui (HTML) | RandomForest | `1.0000` | `1.0000` | `0.9999` |
| **Exp. B′** | 38 (HTML + 12 URL exactes, sans TLD) | Oui (HTML) | RandomForest | `1.0000` | `1.0000` | `0.9994` |
| **Exp. C** | **18 `URL_ONLY` recalculées** | **Non (hors-ligne)** | RandomForest (`max_depth=20, n=200`) | `0.9979` | `0.9974` | `0.9936` |
| **Exp. D** | **10 `HOST_ONLY` normalisées** | **Non (hors-ligne)** | RandomForest (`max_depth=20, n=200`) | `0.8585` | `0.8473` | `0.7404` |

## 3. Benchmark étendu `GridSearchCV` ($K=5$) — Exp. C et D

En complément des 8 modèles de référence (`DummyClassifier`, `PrefixRule`, `LogisticRegression`, `DecisionTree`, `LinearSVC`, `SVC_RBF`, `KNN`, `RandomForest`), `src/ml_benchmark.py` évalue `HistGradientBoostingClassifier` et `ExtraTreesClassifier` par `GridSearchCV` (`GroupKFold(5)`, critère `average_precision`) :

| Exp. | Modèle | CV AP (K=5) | Accuracy | Bal. Acc. | F1 | PR-AUC | FPR | FNR | Brier | Latence 1-URL | Taille |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C** | **HistGradientBoosting (GridSearchCV)** | `0.998378` | `0.995051` | `0.994459` | **`0.994128`** | **`0.998236`** | **`0.001700`** | **`0.009382`** | **`0.004341`** | **`5.63 ms`** | **`0.21 Mo`** |
| **C** | RandomForest (Champion gelé) | `0.998057` | `0.994646` | `0.994088` | `0.993650` | `0.997916` | `0.002292` | `0.009533` | `0.005011` | `106.36 ms` | `30.79 Mo` |
| **C** | ExtraTrees (GridSearchCV) | `0.997594` | `0.979564` | `0.976601` | `0.975385` | `0.997504` | `0.004177` | `0.042621` | `0.015279` | `18.95 ms` | `6.82 Mo` |
| **D** | **HistGradientBoosting (GridSearchCV)** | `0.855643` | `0.811191` | `0.787945` | `0.740554` | `0.859567` | `0.061252` | `0.362857` | `0.136347` | `10.53 ms` | `0.29 Mo` |
| **D** | RandomForest (Champion gelé) | `0.854412` | `0.811191` | `0.787891` | `0.740432` | `0.858522` | `0.060957` | `0.363260` | `0.136525` | `101.06 ms` | `52.44 Mo` |
| **D** | ExtraTrees (GridSearchCV) | `0.855146` | `0.811297` | `0.787559` | `0.739578` | `0.858774` | `0.058443` | `0.366438` | `0.136900` | `9.89 ms` | `8.21 Mo` |

## 4. Étalonnage probabiliste (OOF) et seuillage
- Ajustement strictement hors-pli (`cross_val_predict` sur Train uniquement) via **Platt Scaling** et **Régression Isotonique** (`calibration_summary_C_D.csv`) :
  - En Exp. C (RandomForest), la régression isotonique abaisse l'ECE test de `0.003886` à **`0.000594`** (-84,7 % d'erreur d'étalonnage) et le Brier de `0.005011` à `0.004732`.
  - Le seuil optimal F1 sélectionné sur OOF (`0.56`) porte le F1 test de `0.993650` à `0.993850` (faux positifs réduits de `62` à `52`).
- En Exp. D, le seuil `high_precision` (`0.9356` OOF, documenté `0.9352`) élève la précision à `99,04 %` (`91` FP au lieu de `1 649`) au prix d'un rappel réduit à `47,39 %`.

## 5. Audit de fuite par domaine enregistrable (PSL `eTLD+1`)
Sous split par `Host`, `1 559` domaines enregistrables `eTLD+1` se retrouvent simultanément en Train et Test (`domain_leakage_audit.csv`). En passant au split strict par `RegistrableDomain_PSL` (`0` domaine partagé) :
- **Exp. C** reste quasi-invariante (`PR-AUC` `0.997916` → `0.997905`, soit `-0.00001`).
- **Exp. D** perd `-2,91` points de PR-AUC (`0.858522` → `0.829453`) et `-3,46` points de F1 (`0.740432` → `0.705801`), prouvant que la classification sur nom d'hôte seul profite partiellement de sous-domaines issus d'un même domaine parent.
