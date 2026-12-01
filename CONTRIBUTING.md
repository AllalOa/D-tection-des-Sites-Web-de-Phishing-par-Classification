# Guide de contribution — PROJ-IASD01

## Règles de collaboration et d'anonymat
Ce projet universitaire respecte un **anonymat strict** dans l'ensemble des livrables visibles :
- Utiliser exclusivement les identifiants anonymes officiels de l'équipe : `IASD01`, `IASD15`, `SIAD14`, `SIAD19`, `SIAD20`.
- Ne jamais mentionner de nom réel, prénom, matricule, pseudo GitHub personnel ou adresse courriel personnelle dans le code source, les templates HTML, la documentation ou le rapport.

## Workflow Git recommandé
1. Créer une branche dédiée depuis `main` (ex. `feature/siad14-improvements`).
2. Vérifier la syntaxe et la suite de tests avant tout commit :
   ```bash
   python -m compileall -q src scripts webapp
   python -m pytest -q
   ```
3. Vérifier l'intégrité des artefacts gelés :
   - Les modèles champions `models/best_model_*.joblib` et les métriques gelées `reports/tables/test_metrics_*.csv` sont vérifiés par `delivery_ml/MANIFEST_SHA256.csv` et `tests/test_delivery_ml.py`. Toute nouvelle expérimentation doit écrire dans `models/advanced/`, `models/calibrated/` ou des tables dédiées sans altérer les artefacts gelés.
4. Rédiger des messages de commit atomiques et descriptifs (`feat:`, `fix:`, `test:`, `docs:`).
