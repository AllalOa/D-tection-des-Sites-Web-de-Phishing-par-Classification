# Architecture Technique — PROJ-IASD01 (PhishGuard)

## Vue d'ensemble du système

L'architecture de **PROJ-IASD01** sépare strictement quatre couches afin de garantir la reproductibilité scientifique, l'étanchéité entre entraînement et test, et l'inférence hors-ligne sécurisée sans appel réseau vers les URLs analysées :

```mermaid
flowchart LR
    RAW["Dataset PhiUSIIL CSV\n(235 795 lignes brut)"] --> DL["src/data_loader.py\nDédoublonnage URL -> 235 370"]
    DL --> BF["src/build_features.py\n18 URL_ONLY (C) + 10 HOST_ONLY (D)"]
    DL --> SPL["src/split.py\nGroupShuffleSplit(Host, 80/20)\n+ GroupKFold(K=5)"]
    SPL --> TR["src/train.py & src/ml_benchmark.py\nPipelines sklearn + GridSearchCV"]
    TR --> MOD["models/\nbest_model_{A..D}.joblib\nadvanced/ & calibrated/"]
    TR --> AN["src/analytics.py\nQualité, 62 tests stats, EDA réelle"]
    MOD --> PRD["src/predict.py\nInférence passive + seuils"]
    MOD --> EXP["src/explain.py\nTreeSHAP aligné ColumnTransformer"]
    PRD --> WEB["webapp/webapp/\nFlask PhishGuard + API REST"]
    EXP --> WEB
    AN --> WEB
```

## Organisation des modules

| Répertoire / Module | Rôle principal | Contrainte clé |
|---|---|---|
| `src/config.py` | Schéma des 56 colonnes, listes `URL_ONLY_FEATURES` (18), `PAGE_FEATURES` (26), `DERIVED_FEATURES` (6), `HOST_FEATURES` (10), graine `RANDOM_STATE=42`. | Source unique de vérité |
| `src/data_loader.py` | Chargement CSV brut, suppression des 425 doublons exacts sur `URL`, création de `raw_index`. | Conservation de l'ordre d'origine |
| `src/split.py` | Séparation train/test (`188 492` / `46 878`) groupée par `Host` et `GroupKFold(n_splits=5)`. | 0 hôte partagé entre train et test |
| `src/url_features.py` & `src/host_features.py` | Extracteurs purement lexicaux déterministes (C : 18 variables URL ; D : 10 variables hôte). | Zéro requête HTTP sortante |
| `src/preprocessing.py` | `ColumnTransformer` (`log1p` sur compteurs asymétriques + `StandardScaler` ou `passthrough` + `RareTLDGrouper` optionnel). | `OrdinalEncoder` sans fuite |
| `src/train.py` & `src/evaluate.py` | Entraînement/évaluation des 5 protocoles (`A`, `B`, `B'`, `C`, `D`) et tests `leave-one-TLD-out` / `G1-G2`. | Modèles et CSV de test scellés par SHA-256 |
| `src/ml_benchmark.py` | Benchmark étendu `GridSearchCV` (`HistGradientBoosting`, `ExtraTrees`, `RandomForest`), calibration OOF (Platt & Isotonique), audit `Host` vs `RegistrableDomain_PSL`, analyse d'erreurs FP/FN. | Ne modifie aucun artefact scellé |
| `src/analytics.py` | Audit de qualité (IQR outliers, colinéarité, cohérence train/inférence), 62 tests d'hypothèses avec Bonferroni + BH-FDR, figures EDA réelles. | Reproductibilité directe sur CSV brut |
| `src/explain.py` | Moteur `PhishExplainer` basé sur `shap.TreeExplainer`, résolution d'ordre exact `ColumnTransformer`, graphique Waterfall cumulatif, importance globale. | Additivité vérifiée (`ε < 1e-4`) |
| `src/research/` | Outils complémentaires : `ModelManager` (cache mémoire LRU/singleton), `psl.py` (décomposition `eTLD+1`), `url_parser.py` (IPv6, hôtes sans schéma). | Isolation hors chemin critique gelé |
| `webapp/webapp/` | Serveur Flask (`app.py`, `services.py`) servant 9 vues HTML Bootstrap/Chart.js et 5 routes JSON. | CSP strict `default-src 'self'` |

## Choix architecturaux notables

1. **Séparation entre espace transformé et espace métier dans TreeSHAP** : `build_pipeline` regroupe d'abord les colonnes asymétriques (`log_features`) puis le reste (`pass_features`). `PhishExplainer._resolve_transformed_feature_names()` inspecte `preprocessor.transformers_` pour remapper chaque valeur $\phi_i$ vers son véritable nom métier avant toute agrégation ou visualisation.
2. **Calibration hors-ligne (OOF) séparée** : les calibrateurs Platt (`LogisticRegression` sur logits OOF) et Isotonique sont ajustés uniquement sur les prédictions hors-pli du jeu d'entraînement et sauvegardés dans `models/calibrated/`, permettant d'afficher simultanément le score brut et le risque calibré sans casser le empreinte SHA-256 des modèles gelés.
3. **Intégrité des artefacts gelés** : `delivery_ml/MANIFEST_SHA256.csv` protège les pipelines `best_model_*.joblib` et `test_metrics_*.csv` de référence.
