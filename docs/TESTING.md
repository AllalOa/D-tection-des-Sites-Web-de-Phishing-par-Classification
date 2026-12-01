# Stratégie de Tests Automatisés et Assurance Qualité — PROJ-IASD01

## 1. Exécution des tests

```bash
# Suite complète
python -m pytest -q

# Compilation statique (zéro erreur de syntaxe)
python -m compileall -q src scripts webapp

# Ciblés par module
python -m pytest -q tests/test_explain.py
python -m pytest -q tests/test_data_leakage.py
python -m pytest -q webapp/tests/test_webapp.py
```

## 2. Couverture fonctionnelle et scientifique

| Fichier de test | Périmètre vérifié |
|---|---|
| `tests/test_config.py` | Cohérence des listes de descripteurs (56 colonnes : 18 URL + 26 Page + 6 Derived + métadonnées). |
| `tests/test_data_loader.py` | Suppression des 425 doublons, intégrité de `raw_index`, absence de NaN. |
| `tests/test_data_leakage.py` | Zéro chevauchement d'hôtes train/test et plis GroupKFold, audit PSL `eTLD+1`, calibration ECE. |
| `tests/test_preprocessing.py` | Encodage TLD sans fuite sur test, stabilité déterministe `log1p`. |
| `tests/test_url_features.py` & `test_host_features.py` | Calcul lexical offline, IPv4/IPv6, normalisation `www.` (`if` unique), absence d'appels réseau. |
| `tests/test_build_features.py` | Reproductibilité des matrices traitées `(235 370, 24)` et `(235 370, 16)`. |
| `tests/test_predict.py` | Validation URL C vs D, sélection `model_type` (`random_forest` / `hist_gradient_boosting`), politiques de seuils (`standard`, `high_precision`), rejet d'URLs malformées. |
| `tests/test_explain.py` | Additivité locale TreeSHAP (`ε < 1e-4`) en espace probabilité (RF) et *log-odds* (HGB), non-permutation `ColumnTransformer`, Exp. D sans schéma, Waterfall PNG base64, importance globale. |
| `tests/test_robustness.py` | Études d'ablation (`feature_ablation_results.csv`), sensibilité URL (`url_sensitivity_results.csv`), audit $G_2$ et généralisation multi-graines `Host` vs `PSL`. |
| `tests/test_delivery_ml.py` | Vérification SHA-256 des modèles gelés et tables contre `delivery_ml/MANIFEST_SHA256.csv`. |
| `tests/test_repository_consistency.py` & `test_reproducibility.py` | Cohérence README/tables et déterminisme complet. |
| `tests/test_advanced_research.py` & `tests/advanced/` | Parsing IPv6/hôtes, décomposition PSL et modèles avancés. |
| `webapp/tests/test_webapp.py` | Toutes les routes HTML (`/`, `/quality`, `/eda`, `/statistiques`, `/benchmark`, `/predict`, `/experiments`, `/evaluation/<exp>`, `/limites`), API JSON (`/api/predict`, `/api/explain`, `/api/explain/global/<exp>` avec `RF`/`HGB`), batch CSV, en-têtes CSP et contrôle d'anonymat strict. |

## 3. Résultat vérifié et intégration continue (GitHub Actions)
- Exécution complète avec couverture : `python -m pytest -q --cov=src --cov=webapp/webapp --cov-report=term-missing` $\to$ **`423 passed, 5 skipped`** (`0` échec, couverture `81%–100%` sur les modules cœur et WebApp).
- Validation navigateur headless Playwright (`1600×1000` & `430×900`) : `26` captures archivées dans `docs/captures/` avec `0` erreur JS console.
- Le fichier `.github/workflows/ci.yml` compile `src`, `scripts`, `webapp` puis exécute `python -m pytest -q` (les tests nécessitant `data/raw/*.csv` s'ignorent proprement si le fichier CSV externe n'est pas monté).
