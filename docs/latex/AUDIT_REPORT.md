# Rapport d'Audit Scientifique et Technique — Reconstruction LaTeX (`PROJ-IASD01` / PhishGuard)

**Date de l'audit :** 2026-12-02  
**Branche de travail :** `docs/academic-report-latex` (créée depuis `main` au commit `717f2d7`)  
**Périmètre audité :** `docs/Rapport_Projet.md`, `docs/Rapport_Phishing_IASD01.pdf` (`59` pages), `scripts/generate_report.py`, `README.md`, `src/*.py`, `models/model_metadata_*.json`, `reports/tables/*.csv`, `reports/figures/*.png`, `docs/captures/*.png`, `docs/diagrams/*.png`, `webapp/webapp/app.py`, `.github/workflows/ci.yml`, `tests/`.

---

## 1. Synthèse des résultats vérifiés du dépôt

| Élément | Valeur vérifiée | Source interne de vérification |
|---|---|---|
| Observations brutes PhiUSIIL | `235 795` lignes, `56` colonnes, `0` valeur manquante | `reports/tables/phase4_inspection_summary.csv`, `phase4_duplicates_summary.csv` |
| Doublons exacts d'URL supprimés | `425` lignes | `reports/tables/phase4_duplicates_summary.csv` |
| Observations dédupliquées | `235 370` (`134 850` légitimes = `57,29 %`, `100 520` phishing = `42,71 %`) | `reports/tables/phase4_class_distribution.csv` |
| Recodage de la cible | `phishing = 1 - label` (`label=1` légitime $\to 0$, `label=0` phishing $\to 1$) | `src/config.py` (lignes 59–63) |
| Hôtes distincts (`Host`) | `219 094` (`134 792` légitimes, `84 244` phishing, `58` partagés sur `159` URLs) | `reports/tables/phase4_host_summary.csv` |
| Découpage Train / Test (`GroupShuffleSplit(Host)`) | Train : `188 492` (`107 798` légitimes, `80 694` phishing) ; Test : `46 878` (`27 052` légitimes, `19 826` phishing) | `models/model_metadata_*.json`, `reports/tables/test_metrics_*.csv`, `src/config.py` |
| Tests statistiques formels | `62` tests (`31` Mann-Whitney $U$, `19` $\chi^2$, `4` Shapiro-Wilk, `4` D'Agostino-Pearson $K^2$, `2` Levene/ANOVA, `2` Kruskal-Wallis $H$) | `reports/tables/formal_statistical_tests.csv`, `phase4_hypothesis_tests.csv` |
| Figures, diagrammes et captures | `26` figures (`reports/figures/`), `7` diagrammes (`docs/diagrams/`), `26` captures (`docs/captures/`) | Comptage système fichiers |
| Routes Flask (`webapp/webapp/app.py`) | `17` décorateurs `@app.route` : `10` routes de pages HTML (`/` et alias `/evaluation/<exp>` inclus), `5` endpoints JSON (`/api/predict`, `/api/explain`, `/api/explain/global/<exp>`, `/api/experiments`, `/health`), `2` routes statiques (`/figures/<path>`, `/favicon.ico`) | `webapp/webapp/app.py` |
| Suite de tests (`pytest`) | `423 passed, 5 skipped` (exécutée le 2026-12-02 en `124,80 s`) | Exécution locale `python -m pytest -q` |
| Intégrité des modèles gelés | Préservée sans modification (SHA-256 vérifiés dans `phase5c_artifact_hashes.csv`) | `reports/tables/phase5c_artifact_hashes.csv` |

---

## 2. Incohérences et erreurs identifiées dans l'ancien rapport

### 2.1 Page de garde et métadonnées
1. **Année universitaire erronée :** L'ancien rapport (`docs/Rapport_Projet.md` L8, PDF p. 1) indique `2025–2026` au lieu de `2026–2027` (à confirmer selon les consignes officielles).
2. **Couverture technique non académique :** Présence du nom de branche Git (`feature/siad14-improvements`), de métriques de volume (`235 795 / 235 370`) et d'indicateurs de conformité cours (`≥ 10 000 obs.`), sans en-tête institutionnel complet ni logo officiel de l'École Militaire Polytechnique.
   - **Correction :** Création d'une page de garde institutionnelle sobre (`frontmatter/cover.tex`) intégrant les mentions officielles (République Algérienne Démocratique et Populaire, Ministère de la Défense Nationale, École Militaire Polytechnique, Département Informatique, Spécialité IASD, Module Data Mining), le logo officiel (`docs/latex/figures/logo_emp.jpg`), les codes étudiants (`IASD01`, `IASD15`, `SIAD14`, `SIAD19`, `SIAD20`) et l'année universitaire `2026–2027`, sans aucune donnée technique ni branche Git.

### 2.2 Incohérences bibliographiques
Dans `docs/Rapport_Projet.md`, les numéros de citations dans le texte ne correspondent pas à la bibliographie finale (L822–843), probablement suite à une réorganisation manuelle de la liste :
- **CRISP-DM :** L139 cite `[2]` (qui est l'entrée `UCI Machine Learning Repository`), alors que `Chapman et al. (2000)` est `[22]`.
- **Sahingoz et al. (2019) :** L120 et L125 citent `[3]` (`APWG 2024`), alors que Sahingoz et al. est `[5]`.
- **Verma et Das :** L120 cite `Verma et Das [4]`, mais `[4]` est `Mohammad et al. (2014)` et Verma & Das ne figure pas dans la bibliographie.
- **Data leakage :** L120 cite `[8]` (`Breiman 2001, Random Forests`).
- **SHAP / TreeSHAP :** L132 cite `Lundberg et Lee [6]` (`[6]` = `Ma et al. 2009`) et `TreeSHAP [7]` (`[7]` = `Sahoo et al. 2017`), alors que `Lundberg et al. (2020)` est `[17]` et l'article fondateur NeurIPS 2017 (`Lundberg & Lee, 2017`) est absent de la bibliographie.
- **Calibration :** L132 cite `Platt [9]` (`[9]` = `Ke et al. 2017`), `Zadrozny et Elkan [10]` (`[10]` = `Geurts et al. 2006`), `Guo et al. [11]` (`[11]` = `Platt 1999`), alors que les entrées réelles sont `[11]`, `[12]` et `[13]`.
- **Prasad & Chandra :** L124 indique `(2023)` dans le tableau alors que l'entrée `[1]` indique `janv. 2024` (publication *Computers & Security* vol. 136, janv. 2024, en ligne fin 2023).
- **Correction :** Migration complète vers **BibLaTeX + Biber (style IEEE)** avec clés sémantiques vérifiées dans `docs/latex/references.bib` (auteurs, titres, revues/conférences, années, DOI/URL vérifiés). Suppression de toute citation non vérifiée.

### 2.3 Incohérences statistiques (`Rapport_Projet.md` L311–313 vs CSV sources)
Dans `docs/Rapport_Projet.md`, le texte de la section 7.2 (PDF p. 23) contredit directement le Tableau 5 (PDF p. 24) et les fichiers CSV officiels :

| Variable | Valeur erronée (L311–313) | Valeur réelle corpus complet (`N = 235 370`, `formal_statistical_tests.csv`) | Valeur sensibilité 1/Host (`N = 219 094`, `statistical_host_sensitivity.csv`) |
|---|---|---|---|
| `URLSimilarityIndex` ($|r|$) | `0,974` | **`0,9922`** ($U = 1{,}3502 \times 10^{10}$) | `0,9911` ($\Delta = 0{,}0010$) |
| `LineOfCode` ($|r|$) | `0,902` | **`0,9806`** ($U = 1{,}3423 \times 10^{10}$) | `0,9838` ($\Delta = 0{,}0033$) |
| `NoOfImage` ($|r|$) | `0,833` | **`0,9593`** ($U = 1{,}3280 \times 10^{10}$) | `0,9588` ($\Delta = 0{,}0005$) |
| `URLLength` ($|r|$) | `0,338` | **`0,4634`** ($U = 3{,}6371 \times 10^{9}$) | `0,4009` ($\Delta = 0{,}0624$) |
| `HasSocialNet` ($V$ de Cramér) | `0,7882` | **`0,7839`** ($\chi^2 = 144\,624{,}73$) | `0,7685` ($\Delta = 0{,}0154$) |
| `HasCopyrightInfo` ($V$ de Cramér) | `0,7433` | **`0,7432`** ($\chi^2 = 130\,001{,}74$) | `0,7455` ($\Delta = 0{,}0023$) |
| `IsHTTPS` ($V$ de Cramér) | `0,6067` | **`0,6102`** ($\chi^2 = 87\,650{,}99$) | `0,6565` ($\Delta = 0{,}0463$) |

- **Cause identifiée :** Les valeurs `0,974`, `0,902`, `0,833`, `0,338` provenaient de rédaction manuelle antérieure à la régénération des tests statistiques formels (commit `ac549ba`), où `formal_statistical_tests.csv`, `phase4_hypothesis_tests.csv` et `statistical_host_sensitivity.csv` ont été calculés de manière cohérente sur $N = 235\,370$ et $N_{\text{unique}} = 219\,094$.
- **Correction :** Génération automatique des macros LaTeX (`docs/latex/metrics.tex`) et des tableaux (`docs/latex/tables/generated/`) directement depuis ces CSV.

### 2.4 Incohérences expérimentales et de jeux de données
1. **Nombre de variables des expériences B et B' :**
   - `Rapport_Projet.md` L126 (état de l'art) indique `50, 44 ou 38` descripteurs, mais L349–350 et L430–431 indiquent `B (49 vars)` (*Sans URLSimilarityIndex*) et `B' (46 vars)` (*Page sans composite*).
   - **Source réelle (`src/config.py` L308–331 et `models/model_metadata_*.json`) :**
     - **Expérience A :** `50` variables numériques (`18 URL_ONLY + 26 PAGE + 6 DERIVED`) + `TLD` (`use_tld=True`).
     - **Expérience B :** `44` variables numériques (`18 URL_ONLY + 26 PAGE`, soit A sans les 6 `DERIVED_FEATURES`) + `TLD` (`use_tld=True`).
     - **Expérience B' :** `38` variables numériques (`B` sans les `6` colonnes `URL_ONLY` non reproductibles de `C_EXCLUDED_FEATURES`) + `use_tld=False`.
     - **Expérience C :** `18` variables `URL_ONLY` recalculées (`url_features_all.csv`), `use_tld=False`.
     - **Expérience D :** `10` variables `HOST_ONLY` (`host_features_all.csv`), `use_tld=False`.
2. **Importance globale SHAP de `IsHTTPS` (Exp. C) :**
   - `Rapport_Projet.md` L584 indique `mean(|φ|) = 0,2471` et `mean(φ) = -0,0404`.
   - **Source réelle (`reports/tables/shap_global_importance_C.csv`) :** `mean_abs_shap = 0,206742` (`0,2067`) et `mean_signed_shap = -0,006655` (`-0,0067`).
3. **Diagnostic `phase2f_*.csv` vs split final :**
   - `phase2f_prefix_distribution.csv` et `phase2f_baseline_prefix.csv` rapportent un split de test de `46 632` lignes (`26 923` légitimes, `19 709` phishing, `455` phishing `https://www.`).
   - Le split final consolidé (`GroupShuffleSplit(Host, random_state=42)` utilisé dans `train.py`, `evaluate.py`, `ml_benchmark.py`, `robustness.py`) comporte **`46 878`** lignes de test (`27 052` légitimes, `19 826` phishing, dont `200` phishing `https://www.` formant avec les `27 052` légitimes le sous-groupe $G_2$ de `27 252` URLs).
   - **Correction :** Tous les résultats d'évaluation utilisent le split final `188 492 / 46 878`, et l'écart historique de Phase 2F est explicitement documenté.
4. **Distinction PR-AUC vs Average Precision (AP) :**
   - `src/evaluate.py` et `src/ml_benchmark.py` calculent `pr_auc` via `sklearn.metrics.average_precision_score(y_true, y_score)` (somme pondérée en escalier $\sum_n (R_n - R_{n-1}) P_n$), et non par intégration trapézoïdale `auc(recall, precision)`. Cette distinction mathématique est explicitée au Chapitre II et au Chapitre VI.
5. **Nombre de figures et captures :**
   - L'ancien rapport incluait `37` figures/diagrammes/captures (sur `59` disponibles : `26` dans `reports/figures/`, `7` dans `docs/diagrams/`, `26` dans `docs/captures/`). Le nouveau rapport intègre l'ensemble des visuels pertinents (dont les `26` captures commentées et des diagrammes vectoriels TikZ originaux).

### 2.5 Formules mathématiques et mise en page
- Dans l'ancien PDF (p. 37), la formule sigmoïde de `HistGradientBoosting` (`Rapport_Projet.md` L575) apparaissait en LaTeX brut non rendu en raison d'une imbrication `$$...$$` dans une liste numérotée Markdown.
- **Correction :** Utilisation d'environnements LaTeX natifs (`equation`, `align`, `cases`, `split`) avec numérotation par chapitre et définition systématique de chaque symbole lors de sa première apparition.

### 2.6 Neutralité académique et suppression des comparaisons hors sujet
- **Suppression du Chapitre 18 (`PROJ-RSD22`) :** Retrait complet de la comparaison avec `PROJ-RSD22` et de toute mention de sa note (`17,5/20`).
- **Suppression des formulations promotionnelles :** Remplacement de « preuve empirique irréfutable » (L561), « modèle champion » non nuancé, etc., par une formulation scientifique factuelle précisant systématiquement la population étudiée (`N = 46 878` du split interne PhiUSIIL) et les limites de généralisation.

### 2.7 Informations manquantes ou non enregistrées dans les artefacts
- **Spécifications matérielles exactes (CPU, RAM, OS lors de l'entraînement initial) :** Non enregistrées dans `models/model_metadata_*.json` (seules les versions Python `3.14.2`, `scikit-learn 1.8.0`, `scipy 1.17.0`, `numpy 2.4.0` et les temps d'entraînement/latence sont archivés). Le rapport signale honnêtement cette absence au Chapitre V et VI sans inventer de référence processeur.
- **Validation sur corpus externe indépendant :** Aucun corpus externe (PhishTank, OpenPhish, Tranco) n'a été évalué ; le rapport le souligne explicitement comme limite majeure de validité externe.

---

## 3. Plan de correction automatisé

1. Script `docs/latex/scripts/build_tables.py` générant automatiquement `docs/latex/metrics.tex` (macros `\Metric...`) et les tableaux `.tex` dans `docs/latex/tables/generated/` directement à partir de `reports/tables/*.csv` et `models/model_metadata_*.json`.
2. Bibliographie `docs/latex/references.bib` vérifiée entrée par entrée, compilée via Biber (`style=ieee`).
3. Structure académique en 8 chapitres cohérents + Préliminaires + Introduction générale + Conclusion générale + 5 Annexes.
