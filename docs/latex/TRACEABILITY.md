# Matrice de Traçabilité des Résultats — `PROJ-IASD01` (PhishGuard)

Chaque valeur numérique, tableau et figure du mémoire LaTeX (`docs/latex/`) est relié ci-dessous à sa source vérifiée dans le dépôt.

| Élément du mémoire | Fichier(s) LaTeX | Source(s) interne(s) vérifiée(s) |
|---|---|---|
| Effectifs bruts (`235 795`), doublons (`425`), dédupliqués (`235 370`), `0` NaN | `metrics.tex`, `chapter03_dataset.tex` | `reports/tables/phase4_inspection_summary.csv`, `phase4_duplicates_summary.csv` |
| Distribution des classes (`134 850` légitimes, `100 520` phishing) | `metrics.tex`, `chapter03_dataset.tex` | `reports/tables/phase4_class_distribution.csv` |
| Hôtes distincts (`219 094`), hôtes partagés (`58` / `159` URL) | `metrics.tex`, `chapter03_dataset.tex` | `reports/tables/phase4_host_summary.csv` |
| Préfixes (`https://www.` 100 % légitime) et top 15 TLD | `tab_prefix_contingency.tex`, `tab_top_tlds.tex` | `reports/tables/phase4_prefix_contingency.csv`, `phase4_top_tlds.csv` |
| Décalage `-1` sur `URLLength` (100 % légitimes) et cohérence `RECALC`/`CSV_ONLY` | `chapter03_dataset.tex` | `reports/tables/phase4_original_vs_recalc_bias.csv`, `feature_consistency_audit.csv` |
| `62` tests statistiques formels + sensibilité 1/Host (`219 094`) | `chapter04_statistics.tex`, `tab_stats_*.tex`, `app:statistical_results` | `reports/tables/formal_statistical_tests.csv`, `statistical_host_sensitivity.csv` |
| Définition des protocoles `A (50)`, `B (44)`, `B' (38)`, `C (18)`, `D (10)` | `chapter05_methodology.tex` | `src/config.py`, `models/model_metadata_*.json` |
| Découpage `GroupShuffleSplit` (`188 492` / `46 878`) et `GroupKFold(K=5)` | `chapter05_methodology.tex` | `src/split.py`, `models/model_metadata_*.json`, `reports/tables/test_metrics_*.csv` |
| Benchmark étendu C & D (`HGB`, `RF`, `ExtraTrees`, latence, taille disque) | `tab_ml_benchmark_extended.tex`, `chapter06_results.tex` | `reports/tables/ml_benchmark_extended_C_D.csv` |
| Métriques complètes des 10 approches sur `A`, `B`, `B'`, `C`, `D` | `tab_test_metrics_all_exp.tex`, `app:statistical_results` | `reports/tables/test_metrics_*.csv` |
| Calibration OOF (`Platt`, `Isotonic`, Brier, ECE) & vérif. indépendante | `tab_calibration_summary.tex`, `chapter06_results.tex` | `reports/tables/calibration_summary_C_D.csv`, `calibration_independent_check.csv` |
| Politiques de seuils OOF (`Standard`, `Optimal_F1`, `High_Precision`) | `tab_threshold_oof.tex`, `chapter06_results.tex` | `reports/tables/threshold_oof_analysis_C_D.csv` |
| Ablation, sensibilité URL, sous-groupe $G_2$ et splits `Host` vs `PSL` | `tab_ablation.tex`, `tab_url_sensitivity.tex`, `tab_subgroup_g2.tex`, `tab_psl_splits.tex` | `feature_ablation_results.csv`, `url_sensitivity_results.csv`, `subgroup_g2_detailed.csv`, `domain_generalization_splits.csv` |
| Explicabilité globale TreeSHAP et importance par permutation | `tab_shap_global_C.tex`, `tab_shap_global_D.tex` | `shap_global_importance_C.csv`, `shap_global_importance_D.csv`, `permutation_importance_C.csv` |
| Routes Flask (`17` décorateurs) et contrats API JSON | `chapter07_application.tex`, `app:api_contracts` | `webapp/webapp/app.py` |
| Tests (`423 passed, 5 skipped`), CI et empreintes SHA-256 | `chapter08_quality.tex`, `tab_artifact_hashes.tex` | Exécution `pytest -q`, `.github/workflows/ci.yml`, `phase5c_artifact_hashes.csv` |
