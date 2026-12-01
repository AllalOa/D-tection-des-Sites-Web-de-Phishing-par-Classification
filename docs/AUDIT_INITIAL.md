# AUDIT INITIAL DU PROJET — PROJ-IASD01

**Date de l'audit :** 1er décembre 2026  
**Branche Git active :** `feature/siad14-improvements` (base : commit `8e31f8b`)  
**Périmètre :** Intégralité du dépôt (données, prétraitement, pipelines ML, protocoles A/B/B'/C/D, tests statistiques, moteur SHAP, application Flask PhishGuard, suite Pytest, CI GitHub Actions, documentation et rapport PDF).

---

## 1. État initial du dépôt et environnement

- **Dépôt :** `D-tection-des-Sites-Web-de-Phishing-par-Classification` (76 commits sur la branche courante, 8 contributeurs Git historiques).
- **Environnement Python vérifié :** Python 3.14.2 (`scikit-learn==1.8.0`, `pandas==2.3.3`, `numpy==2.4.0`, `scipy==1.17.0`, `statsmodels==0.15.0`, `Flask==3.1.3`, `shap==0.54.1`, `pytest==9.2.0`).
  - *Constat initial :* `tldextract==5.3.0` et `requests` (pourtant listés dans `requirements.txt`) n'étaient pas installés dans l'interpréteur global, provoquant 15 erreurs de collecte Pytest dès le premier lancement (`ModuleNotFoundError: No module named 'tldextract'`).
  - *Données brutes :* `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv` absent du dossier de travail (fichier ignoré par `.gitignore`, archive disponible localement dans `Téléchargements` et extraite dans `data/raw/` pour l'audit).

### Résultats réels des tests initiaux (`python -m pytest -q`)

| Contexte d'exécution | Réussis (`passed`) | Échoués (`failed`) | Ignorés (`skipped`) | Erreurs de collecte |
|---|---:|---:|---:|---:|
| Sans `tldextract` installé | 0 | 0 | 0 | 15 fichiers |
| Après `pip install -r requirements.txt` (sans CSV brut) | 342 | 0 | 61 | 0 |
| Avec `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv` extrait | **378** | **10** | **15** | 0 |

---

## 2. Points forts existants

1. **Protocoles scientifiques structurés (A, B, B', C, D) :** Séparation claire entre modèles dépendant du contenu HTML (A, B, B') et modèles hors ligne autonomes (C : 18 variables `URL_ONLY`, D : 10 variables `HOST_ONLY`).
2. **Prévention du data leakage :** `GroupShuffleSplit` (80/20, `random_state=42`) et `GroupKFold(n_splits=5)` par `Host`, `Pipeline` + `ColumnTransformer` avec `TLDGrouper` appris sur Train uniquement.
3. **Intégrité cryptographique et audit de livraison :** Présence de `delivery_ml/MANIFEST_SHA256.csv`, `docs/PHASE8A_FINAL_SCIENTIFIC_AUDIT.md`, `docs/LIMITATIONS.md` (analyse des biais `https://www.`, décalage `-1` de `URLLength`, sous-groupes G1/G2).
4. **Application Flask fonctionnelle hors ligne :** Assets Bootstrap/Chart.js auto-hébergés, en-têtes CSP/sécurité stricts, 4 volets académiques (`/quality`, `/eda`, `/statistiques`, `/benchmark`) + `/predict`, `/experiments`, `/evaluation/<exp>`, `/limites`, `/api/predict`, `/api/explain`.
5. **Modèles avancés documentés :** Benchmarks exploratoires XGBoost, LightGBM, CatBoost avec calibration OOF et tests appariés par hôte dans `src/research/advanced_models/`.

---

## 3. Bugs critiques et faiblesses identifiés

### 3.1 Bugs bloquants et scientifiques (P0 / P1)

1. **Régression critique du split par hôte (`src/host_features.py` ligne 91) :**
   - Le commit `ec94599` a remplacé `if host.startswith("www."):` par `while host.startswith("www."):`.
   - Sur la ligne 23317 de PhiUSIIL (`http://www.www.woodandthimble.com/...`), cela fusionne deux hôtes distincts (`219 094` → `219 093`), décalant `GroupShuffleSplit` de **188 492 / 46 878** vers **187 270 / 48 100** et cassant 7 tests (`test_phase5c`, `test_phase6a`, `test_phase6c`, `test_phase7a`).
2. **Bug de permutation des features SHAP (`src/explain.py` ligne 195) :**
   - Le `ColumnTransformer` de `src/preprocessing.py` réordonne les colonnes en `log_cols + passthrough_cols` (11 + 7 pour C ; 6 + 4 pour D).
   - `PhishExplainer.explain()` calcule `shap_values(X_trans)` sur la matrice réordonnée mais associe ensuite `zip(self.feature_names, phi_values)` dans l'ordre initial `URL_ONLY_FEATURES` / `HOST_FEATURES`.
   - **Conséquence :** 15 des 18 contributions SHAP de l'expérience C (et 8/10 en D) sont attribuées au mauvais nom de variable (seuls `URLLength`, `DomainLength` et `IsHTTPS` conservaient leur indice en C). Les tests `test_explain.py` ne vérifiaient que l'additivité (invariante par permutation).
3. **`build_features.py` cassé sur `raw_index` (`src/build_features.py` ligne 72) :**
   - `load_data()` ne conserve pas l'index brut avant déduplication (`raw_index`), faisant échouer 2 tests de `test_build_features.py` dès que le CSV brut est présent.
4. **Métriques factices codées en dur dans l'application Web (`webapp/webapp/services.py` lignes 512-523) :**
   - `load_model_benchmarks()` renvoie des chiffres inventés pour `DecisionTree` (`F1=0.9850` vs `0.9938` réel dans `test_metrics_C.csv`), `LogisticRegression` (`F1=0.9520` vs `0.9773` réel) et inclut une règle `DecisionTree (depth=1 sur URLSimilarity)` inexistante en Expérience C (`F1=0.9650`), en omettant `LinearSVC`, `KNN`, `SVC_RBF` et `PrefixRule` présents dans les CSV réels.
5. **Incohérences dans `quality.html` / `services.py` (`load_quality_control`) :**
   - La taxonomie affiche `URL_ONLY=18`, `PAGE=32`, `DERIVED=6`, `METADATA=6` (total = 62 au lieu de 56 ; `PAGE_FEATURES` contient 26 variables).
6. **Erreurs méthodologiques et d'annotation dans les tests statistiques (`reports/tables/phase4_hypothesis_tests.csv`) :**
   - `URLLength_par_TLD` (Kruskal-Wallis) indique `p_raw = 1.17e-09` et `eta^2 = 0.0291` (effet faible), mais son interprétation affirme `"Moyenne a Forte (p < 1e-15)"`.
   - La correction de Bonferroni multiplie par `50` au lieu de `56` (nombre réel de tests dans la table).
   - Le test de Shapiro-Wilk est présenté sans taille d'échantillon documentée ni mise en garde sur sa sensibilité asymptotique sur grand corpus, et avec une métrique non standard (`"Ecart a la normale" = 1 - W`).
7. **Violations strictes de l'anonymat académique :**
   - Noms réels, prénoms, pseudos GitHub et e-mails présents dans le code, la Webapp, le README et le rapport :
     - `webapp/webapp/templates/predict.html` (lignes 107, 113, 288)
     - `README.md` (ligne 57)
     - `docs/Rapport_Projet.md` (lignes 161, 215, 256)
     - `src/explain.py`, `tests/test_explain.py`, `src/research/*`, `reports/advanced/*`, `AUDIT.md`, `MEMBER_TASKS.md`, `COMMIT_PLAN.md`, `SIAD19_PERSONAL_CONTRIBUTION_AUDIT.md`.

### 3.2 Manques fonctionnels, ML, UI et documentaires (P1 / P2)

- **Données traitées manquantes localement :** `data/processed/url_features_all.csv` et `host_features_all.csv` non générés (causant `FileNotFoundError` dans 3 tests dès que `RAW_CSV` existe).
- **Évaluation ML incomplète :** Absence de `Accuracy`, `Balanced Accuracy`, `FPR`, `FNR`, courbes de calibration / Brier Score et analyse d'erreur détaillée dans les sorties standard d'évaluation et dans le benchmark web.
- **Explicabilité SHAP limitée :** Pas d'explicabilité globale (`mean(|phi_i|)`), pas de véritable graphique Waterfall cumulatif (`base_value` → `f(x)`), pas d'interprétation textuelle contextualisée avec la valeur observée et les biais connus (`https://www.`), pas de fallback propre si un modèle non arborescent est évalué.
- **Interface Web (`webapp/`) :**
  - Page `/eda` : le filtre `"Structure & TLD"` (`data-filter="Structure"`) ne correspond pas aux catégories `"Catégoriel"`, `"Bivarié"`, `"Tests Stats"` (3 figures inaccessibles par filtre).
  - Page `/statistiques` : KPIs de synthèse codés en dur (`19`, `31`, `56`, `p < 1e-15`).
  - Page `/benchmark` : pas de filtrage/tri/recherche sur les résultats CSV par lot, pas de sélection C vs D pour le lot, pas de courbes ROC/PR/calibration comparatives interactives.
  - Page `/predict` : pas d'exemple prédéfini pour l'expérience D (hôte sans schéma), pas de distinction claire entre probabilité brute et score calibré / niveau de risque.
- **CI (`.github/workflows/ci.yml`) :** N'exécute que 7 fichiers de test sur 22.
- **Documentation et rapport :**
  - `docs/captures/` inexistant (0 capture réelle de l'application).
  - `docs/Rapport_Projet.md` (269 lignes, PDF 17 pages) contient des erreurs factuelles (`Exp. D: 8 descripteurs` au lieu de 10, `PAGE: 32` au lieu de 26, `RandomForest (100)` au lieu de `200` en C, exemples SHAP non vérifiés), ne couvre pas les 15 chapitres attendus (état de l'art, diagrammes d'architecture, tests/CI, organisation par codes, guide complet).
  - Manque la documentation technique modulaire (`ARCHITECTURE.md`, `INSTALLATION.md`, `USER_GUIDE.md`, `ML_METHODOLOGY.md`, `EXPLAINABILITY.md`, `API.md`, `TESTING.md`, `SECURITY_AND_LIMITATIONS.md`, `CHANGELOG.md`, `CONTRIBUTING.md`).

---

## 4. Conformité aux exigences du cours (état initial)

| Exigence du cours | État vérifié dans le code | Verdict |
|---|---|---|
| Anonymat strict (codes `IASD01, IASD15, SIAD14, SIAD19, SIAD20` uniquement) | Noms/pseudos dans `predict.html`, `README.md`, `Rapport_Projet.md`, `src/`, `tests/` | **Non conforme** |
| $\ge 10\,000$ observations | 235 795 brutes / 235 370 dédupliquées | **Conforme** |
| $\ge 10$ attributs | 50 numériques + TLD (C = 18, D = 10) | **Conforme** |
| $\ge 2$ tests statistiques pertinents | 56 tests calculés (Mann-Whitney, Chi2, Kruskal-Wallis, ANOVA, Shapiro-Wilk), mais erreurs d'annotation/correction | **Partiel** |
| Utilisation de `GridSearchCV` | Implémenté et exécuté dans `src/train.py` | **Conforme** |
| Validation croisée $K \ge 5$ | `GroupKFold(n_splits=5)` par `Host` | **Conforme** |
| Aucun Deep Learning / LLM classifieur | Uniquement modèles classiques sklearn (+ boosters optionnels) | **Conforme** |
| Reproductibilité des expériences | Cassée sur `Host` par `while host.startswith("www.")` et manque `raw_index` | **Non conforme** |
| Justification scientifique & traçabilité | Présente mais entachée par faux chiffres dans `/benchmark` et bug SHAP | **Partiel** |
| Mention transparente d'utilisation d'outils IA | Absente du rapport actuel | **Manquante** |

---

## 5. Plan d'action priorisé

1. **P0 — Restaurer l'intégrité des données, du split et des tests :**
   - Corriger `extract_host` (`if host.startswith("www."):` pour préserver les `219 094` hôtes et le split exact `188 492 / 46 878`), documenter `www.www.` ; ajouter `raw_index` dans `data_loader.py` / `build_features.py` ; générer `url_features_all.csv` et `host_features_all.csv` ; fiabiliser les skip guards des tests.
2. **P0 — Anonymisation stricte :**
   - Purger tout nom réel, pseudo GitHub ou email du code, des templates Web, du `README.md`, des docs et du rapport ; utiliser exclusivement les codes `IASD01`, `IASD15`, `SIAD14`, `SIAD19`, `SIAD20`.
3. **P0 — Correction scientifique du moteur SHAP (`src/explain.py`) :**
   - Corriger l'alignement exact des colonnes transformées (`preprocessor` output order → feature names), ajouter l'explicabilité globale, produire un vrai graphique Waterfall cumulatif, enrichir l'explication humaine contextualisée et ajouter des tests de correspondance exacte des features.
4. **P1 — Qualité des données, EDA & Tests Statistiques :**
   - Auditer et exporter des tables vérifiées de qualité, distributions, valeurs aberrantes, corrélations et tests statistiques (correction exacte sur le nombre réel de tests, interprétation rigoureuse de Shapiro-Wilk sur grand échantillon, tailles d'effet exactes).
5. **P1 — Évaluation ML & Calibration :**
   - Calculer sur les modèles réels (sans casser les protocoles existants) les métriques complètes (Accuracy, Balanced Accuracy, FPR, FNR, Brier Score, courbes ROC/PR/calibration, analyse des FP/FN) et les exporter dans `reports/tables/`.
6. **P1 — Amélioration de l'application Web PhishGuard :**
   - Remplacer les données codées en dur de `/benchmark` et `/quality` par les vrais CSV ; corriger les filtres `/eda` et compteurs `/statistiques` ; enrichir `/predict` (Waterfall SHAP, importance globale, exemples C & D, score vs probabilité calibrée) et `/benchmark` (filtrage/tri du lot CSV, sélection C/D, graphiques comparatifs).
7. **P1 — Tests & CI :**
   - Étendre la suite Pytest (anti-fuite, correspondance SHAP, calibration, routes API, lot CSV, non-régression `extract_host`/`build_features`) et exécuter toute la suite dans `.github/workflows/ci.yml`.
8. **P2 — Validation fonctionnelle, captures réelles, rapport académique complet (MD/PDF/DOCX) et plan de commits.**
