# Explicabilité Locale et Globale TreeSHAP — PROJ-IASD01

## 1. Principe mathématique et garantie d'efficience

Le module `src/explain.py` (`PhishExplainer`) repose sur `shap.TreeExplainer` appliqué aux classifieurs arborescents des expériences `C` et `D`, avec deux espaces exacts selon `model_type` :
- **`random_forest` (`shap_space = "probability"`)** :
  $$f(x) = \phi_0 + \sum_{i=1}^{M} \phi_i(x)$$
  où $\phi_0 = \mathbb{E}[f(X)]$ (`0.4279` en Exp. C) et $|\phi_0 + \sum \phi_i - \hat{p}(x)| < 10^{-4}$ ($\approx 2{,}5 \times 10^{-15}$ en pratique).
- **`hist_gradient_boosting` (`shap_space = "log_odds"`)** :
  $$F(x) = \phi_0 + \sum_{i=1}^{M} \phi_i(x), \qquad \hat{p}(x) = \sigma(F(x)) = \frac{1}{1 + e^{-F(x)}}$$
  vérifiant $|\sigma(\phi_0 + \sum \phi_i) - \hat{p}(x)| < 10^{-4}$ (observé `0.0e+00` sur les captures live).

## 2. Correctif critique de l'alignement `ColumnTransformer`

Dans le pipeline d'entraînement, le préprocesseur réordonne les variables : les colonnes numériques à transformation `log1p` passent avant les colonnes `passthrough` (`build_pipeline` -> `[log_cols, pass_cols]`).
- **Bug historique** : les indices de sortie de `TreeExplainer` étaient associés à l'ordre initial `URL_ONLY_FEATURES`, ce qui permutait **15 variables sur 18** en Exp. C.
- **Correction** : `PhishExplainer._resolve_transformed_feature_names()` reconstruit dynamiquement l'ordre exact des colonnes sorties par `preprocessor.transformers_`, puis mappe chaque $\phi_i$ par son nom exact avant de générer le Waterfall, les facteurs polarisants et les résumés.

## 3. Distinction score brut vs risque calibré et traçabilité des replis
- **Score brut $f(x)$** : sortie directe du modèle (`RandomForest` ou `HistGradientBoosting`), exactement expliquée par TreeSHAP.
- **Risque calibré (`calibrated_risk`)** : projection monotone du score brut par le calibrateur **Isotonique OOF** correspondant (`models/calibrated/calibrator_{C,D}_RandomForest.joblib` ou `models/calibrated/calibrator_{C,D}_HistGradientBoosting.joblib`), associée à un niveau de risque discret (`Faible`, `Modéré`, `Élevé`, `Critique`).
- **Replis non silencieux** : si un descripteur devait manquer ou être non fini, `_extract_features_df()` journalise un avertissement et renseigne explicitement `fallback_features_used` dans la réponse JSON (jamais de mise à zéro silencieuse).

## 4. Importance globale TreeSHAP (échantillon test $n = 500$)

| Rang | Exp. C (`mean |φᵢ|`) | Exp. D (`mean |φᵢ|`) |
|---:|---|---|
| 1 | `IsHTTPS` (`0.2067`) | `HostNoOfSubDomain` (`0.0967`) |
| 2 | `URLLength` (`0.1057`) | `HostLength` (`0.0521`) |
| 3 | `LetterRatioInURL` (`0.0575`) | `HostLetterRatio` (`0.0465`) |
| 4 | `NoOfLettersInURL` (`0.0524`) | `HostNoOfDigits` (`0.0412`) |
| 5 | `NoOfDegitsInURL` (`0.0504`) | `HostDigitRatio` (`0.0408`) |
| 6 | `DomainLength` (`0.0441`) | `HostTLDLength` (`0.0350`) |
