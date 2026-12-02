# Journal des modifications (Changelog) — PROJ-IASD01

Toutes les évolutions notables du projet **PROJ-IASD01 — Détection des Sites Web de Phishing par Classification** sont consignées ici.

## [2.3.0] — Décembre 2026 (Mémoire académique LaTeX officiel & Audit scientifique)

### Ajouté
- **Mémoire académique modulaire en LaTeX (`docs/latex/`)** :
  - Architecture en 8 chapitres, préliminaires, introduction/conclusion générales et 5 annexes (`A` à `E`), compilée par `LuaLaTeX` + `Biber` (style IEEE, `27` références vérifiées).
  - Génération automatique des macros (`docs/latex/metrics.tex`) et des `19` tableaux LaTeX (`docs/latex/tables/generated/`) directement depuis `reports/tables/*.csv` et `models/model_metadata_*.json` via `docs/latex/scripts/build_tables.py`.
  - Diagrammes vectoriels TikZ, figures scientifiques EDA/SHAP/calibration et intégration lisible des `26` captures réelles de l'application Web et des `4` diagrammes de conception.
  - Livraison officielle [`docs/Rapport_Phishing_IASD01_LaTeX.pdf`](docs/Rapport_Phishing_IASD01_LaTeX.pdf) (`74` pages) et archive autonome Overleaf [`docs/Rapport_Phishing_IASD01_LaTeX_sources.zip`](docs/Rapport_Phishing_IASD01_LaTeX_sources.zip), accompagnées des audits `AUDIT_REPORT.md`, `TRACEABILITY.md` et `COMPARISON_OLD_VS_NEW.md`.

### Corrigé
- **Alignement scientifique et statistique** : résolution des écarts de l'ancien rapport Markdown (corrélations bisériales $|r|$, valeurs ANOVA/Levene de `formal_statistical_tests.csv`, nombre exact de variables `A=50`, `B=44`, `B'=38`, `C=18`, `D=10`, importance SHAP `IsHTTPS = 0,2067`, séparation explicite des limites de validité interne/externe et des conditions d'application des tests).
- **Typographie et exclusion LaTeX** : correction de la numérotation des annexes dans les sommaires (`TocPartNameFull=false`), mise en page des acronymes, des captures et des diagrammes TikZ, et mise à jour de `.gitignore` pour exclure les fichiers auxiliaires de compilation LaTeX.

## [2.2.0] — Décembre 2026 (Mission Finale — Robustesse, HistGB & Mémoire 59 pages)

### Ajouté
- **Étude complète de biais, ablation et robustesse (`src/robustness.py`)** :
  - Ablation progressive des attributs (`C_full_18`, `C_no_IsHTTPS_17`, `C_no_prefix_len_14`, `C_lexical_ratios_10`, `D_host_only_10`) prouvant la chute à `PR-AUC = 0.8745` (`G2: 0.2403`) sans les signaux de préfixe/longueur.
  - Tests de sensibilité syntaxique sur `1 000` URLs stratifiées (`0%` bascule sur casse, `63,3%` sur slash final, `61,2%` sur suppression `www.`).
  - Audit ciblé du sous-groupe $G_2$ (`27 252` URLs `https://www.`) et évaluation multi-graines (`5` seeds) `Host` vs `RegistrableDomain_PSL`.
- **Intégration bout-en-bout de `HistGradientBoostingClassifier` (`src/predict.py`, `src/explain.py`, `webapp/`)** :
  - Support du paramètre `model_type` (`random_forest` / `hist_gradient_boosting`) en inférence unitaire, lot CSV, API JSON et TreeSHAP (espace *log-odds* avec vérification $\sigma(\phi_0 + \sum \phi_i) = \hat{p}$).
  - Calibration OOF dédiée (`models/calibrated/calibrator_{C,D}_HistGradientBoosting.joblib`) et vérification sur pli indépendant (`calibration_independent_check.csv`).
- **Sensibilité statistique intra-hôte (`src/analytics.py`)** : invariance des tailles d'effet vérifiée sur `219 094` hôtes uniques (`1` observation par hôte, `statistical_host_sensitivity.csv`).
- **Mémoire académique final (`docs/Rapport_Projet.md`, `scripts/generate_report.py`)** : refonte complète en 20 chapitres avec 7 diagrammes (`docs/diagrams/`), 26 captures réelles (`docs/captures/`), génération PDF multi-passes (`59` pages avec TOC/LOF/LOT paginés) et export DOCX.

## [2.1.0] — Décembre 2026 (Lot d'amélioration SIAD14)

### Corrigé
- **Alignement strict des features TreeSHAP (`src/explain.py`)** : résolution de l'ordre réel des colonnes produites par `ColumnTransformer` (`log_features` suivies de `pass_features`). Auparavant, 15 des 18 variables de l'Expérience C étaient permutées lors du mapping vers les explications locales.
- **Validation des entrées Expérience D dans SHAP (`src/explain.py`)** : support des noms d'hôtes sans schéma explicite (`http://`/`https://`) via `_validate_url(url, experiment="D")`.
- **Reproductibilité `build_features` et `host_features` (`src/host_features.py`, `src/data_loader.py`, `src/build_features.py`)** :
  - Correction de la normalisation `www.` (`if host.startswith("www.")` au lieu de `while`) rétablissant exactement `219 094` hôtes distincts et le découpage `188 492 / 46 878`.
  - Préservation de `raw_index` avant dédoublonnage et ajout de `--set [url|host|all]` dans `src/build_features.py`.
- **Cohérence taxonomie WebApp (`webapp/webapp/services.py`)** : correction du compteur `PAGE / HTML` (`26` variables au lieu de `32`, total exact `56`), suppression du benchmark codé en dur (remplacement par chargement dynamique des CSV réels), et ajout de `/favicon.ico` (zéro 404 console).
- **Correction des figures EDA (`src/analytics.py`)** : remplacement des boxplots synthétiques (`phase4_url_length_boxplot.png`) et du panneau vide `LineOfCode == 0` (`phase4_page_features_bias.png`) par des visualisations calculées directement sur les 235 370 URLs dédoublonnées.
- **Anonymat académique strict** : suppression des noms réels, pseudos GitHub et adresses courriel personnelles dans le code, les templates HTML, le README et les rapports.

### Ajouté
- **Benchmark étendu GridSearchCV & Calibration OOF (`src/ml_benchmark.py`)** :
  - Comparaison `HistGradientBoostingClassifier`, `ExtraTreesClassifier` et `RandomForestClassifier` sous `GroupKFold(K=5)` (`Exp. C` : HGB `PR-AUC = 0.998236`, `F1 = 0.994128`, `Brier = 0.004341`, latence `5.6 ms` sur 1 ligne).
  - Étalonnage probabiliste OOF (Platt Sigmoid & Régression Isotonique) réduisant l'ECE test RF C de `0.00389` à `0.00059`.
  - Audit de sensibilité au découpage **Host vs Domaine Enregistrable PSL (`eTLD+1`)** révélant 1 559 domaines enregistrables partagés.
  - Analyse structurelle des erreurs FP/FN (`error_breakdown_C_D.csv`).
- **Analytique statistique rigoureuse (`src/analytics.py`)** : 62 tests formels (Shapiro-Wilk + D'Agostino-Pearson K2, Levene, Kruskal-Wallis H, ANOVA, Mann-Whitney U, Chi-deux) avec corrections exactes Bonferroni (`m=62`) et Benjamini-Hochberg FDR, plus audit de valeurs aberrantes (IQR), colinéarité (`|ρ| ≥ 0.85`) et cohérence Train vs Hors-ligne.
- **Explicabilité enrichie (`src/explain.py` & `/api/explain/global/<exp>`)** : vrai graphique Waterfall cumulatif, résumé en langage naturel, distinction score brut vs risque calibré isotonique, suivi explicite non-silencieux des replis (`fallback_features_used`), importance globale TreeSHAP (500 échantillons de test C et D).
- **Documentation & tests** : extension de la suite pytest (> 400 tests exécutables), workflow CI complet, captures réelles de l'application Web (`docs/captures/`), documentation technique modulaire (`docs/*.md`) et refonte complète du rapport académique (`docs/Rapport_Projet.md`, PDF et DOCX).

## [2.0.0] — Novembre 2026
- Application web Flask V2 (`PhishGuard`) avec 4 volets académiques (`/quality`, `/eda`, `/statistiques`, `/benchmark`), inférence par lot CSV et module TreeSHAP (`/api/explain`).
- Module de recherche avancée (`src/research/`) et décomposition PSL sans dépendance réseau externe.

## [1.0.0] — Octobre 2026
- Pipeline initial CRISP-DM sur PhiUSIIL (235 795 -> 235 370 URLs), protocoles A, B, B′, C et D avec découpage étanche par `Host`.
