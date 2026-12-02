# PROJ-IASD01 — Détection des Sites Web de Phishing par Classification

Système complet de Machine Learning et Data Mining (méthodologie CRISP-DM) pour la détection en temps réel de sites web de phishing à partir du dataset **PhiUSIIL** (UCI id 967, ~235 795 lignes).

**Dépendance du modèle :** scikit-learn 1.8.0 (version enregistrée dans les métadonnées). Le CSV fourni localement n'est pas authentifié par le projet.

---

## 1. Installation Rapide

```bash
# 1. Cloner ou ouvrir le dossier du projet
cd D-tection-des-Sites-Web-de-Phishing-par-Classification

# 2. Créer et activer un environnement virtuel
python -m venv venv
source venv/bin/activate        # Linux / MacOS
.\venv\Scripts\activate         # Windows

# 3. Installer les dépendances du projet
pip install -r requirements.txt
```

Les dépendances des modèles de recherche avancés sont séparées dans
`requirements-research.txt` ; elles ne sont nécessaires que pour relancer ces benchmarks.

---

## 2. Lancement de l'Application Web Interactive (PhishGuard)

L'application web Flask comprend **les 4 volets académiques formels du barème** ainsi que l'inférence par lot et le test d'URL unitaire :

```bash
# Lancement direct en mode local
python webapp/webapp/app.py
```
Accéder ensuite à l'interface dans votre navigateur : **http://127.0.0.1:5000**

### Structure des 4 Volets dans l'Application :
1. **Volet 1 · Contrôle Qualité (`/quality`) :**
   - Visualisation des contrôles d'intégrité et des résultats présents dans les artefacts.
2. **Volet 2 · EDA Interactive (`/eda`) :**
   - Galerie analytique de **10 figures scientifiques haute résolution** (distributions univariées, corrélations de Spearman vs Pearson, boxplots de longueur, tailles d'effet Cramér, biais de protocole `https://www.`, etc.).
   - Filtres interactifs par catégorie.
3. **Volet 3 · Validation Statistique Formelle (`/statistiques`) :**
   - Les 4 familles de tests d'hypothèses obligatoires :
     * **Test du Chi-deux ($\chi^2$) d'indépendance** sur 19 variables binaires ($V$ de Cramér).
     * **Kruskal-Wallis $H$ & ANOVA à 1 facteur** sur les groupes multi-TLD ($p < 10^{-15}$).
     * **Test de normalité de Shapiro-Wilk** ($W < 0.85$, $p < 0.001$, justifiant les approches non-paramétriques).
     * **Test de Mann-Whitney $U$** sur 31 variables continues ($r$ bisérial de rang).
   - Formulation explicite de $H_0$, $H_1$, statistiques, p-values brutes et ajustées (Bonferroni, Benjamini-Hochberg FDR) et interprétations scientifiques.
4. **Volet 4 · Benchmark Multi-Modèles & Inférence par Lot (`/benchmark`) :**
   - Comparaison complète sur CSV réel : `HistGradientBoosting` (`GridSearchCV`, PR-AUC `0.9982`, latence `5.6 ms`, `0.21 Mo`), `RandomForest` (Champion gelé, PR-AUC `0.9979`), `ExtraTrees`, `LinearSVC`, `LogisticRegression`, `SVC_RBF`, `DecisionTree`, `KNN`, `PrefixRule` et `DummyClassifier`.
   - **Moteur d'inférence par lot :** Téléversez un fichier CSV (max `500` URLs) avec choix du protocole (`C`/`D`) et de l'algorithme (`RandomForest` / `HistGradientBoosting`), et exportez les résultats enrichis au format CSV.
5. **Inférence Temps Réel & Explicabilité SHAP (`/predict`) :**
   - Test hors ligne d'une URL avec choix du protocole (`C` / `D`), de l'algorithme (`RandomForest` en probabilité ou `HistGradientBoosting` en *log-odds*) et du seuil (`Standard` / `Haute Précision` sur D).
   - **Explicabilité Locale TreeSHAP (`IASD15` / `SIAD14`) :** Décomposition additive exacte avec alignement strict `ColumnTransformer` (espace probabilité pour RF, espace *log-odds* avec $\sigma(\text{logit}) = \hat{p}$ pour HGB), facteurs polarisants, risque calibré isotonique OOF, graphique Waterfall cumulatif et routes API `/api/explain` & `/api/explain/global/<exp>`.
   - **Audit Biais, Ablation & Robustesse (`/limites`, `src/robustness.py`) :** Étude d'ablation (`18 -> 14 -> 10` variables), sensibilité syntaxique sur `1 000` URLs (`63,3%` bascule sur slash final), analyse du sous-groupe critique $G_2$ (`27 252` URLs) et audit multi-graines `Host` vs `RegistrableDomain_PSL`, plus vérification de sensibilité statistique à 1 observation par hôte (`219 094` hôtes).
   - **Rapport Académique Officiel (LaTeX) :** Le mémoire académique officiel est produit en LaTeX modulaire (`docs/latex/main.tex`, compilé via `LuaLaTeX` + `Biber` avec tables/macros générées par `docs/latex/scripts/build_tables.py`) et livré sous [`docs/Rapport_Phishing_IASD01_LaTeX.pdf`](docs/Rapport_Phishing_IASD01_LaTeX.pdf) (`74` pages) accompagné de l'archive autonome Overleaf [`docs/Rapport_Phishing_IASD01_LaTeX_sources.zip`](docs/Rapport_Phishing_IASD01_LaTeX_sources.zip). Voir le guide [`docs/latex/README.md`](docs/latex/README.md).

---

## 3. Lancement des Tests Automatisés (Pytest)

La suite couvre notamment l'intégrité des données, les pipelines, l'anti-fuite, le parsing URL et
l'application web. Certains tests dépendent du CSV brut ou d'artefacts avancés optionnels :

```bash
python -m pytest -q
```

## 4. Données et reproduction

Le CSV brut n'est pas distribué avec le dépôt. Obtenez manuellement PhiUSIIL depuis la fiche
UCI ML Repository, record 967, vérifiez ses conditions de réutilisation, puis placez-le dans
`data/raw/` ou utilisez `--raw-csv`. Le projet ne télécharge ni n'authentifie le fichier
fourni. Les données brutes et transformées sont ignorées par Git.

Générer les caractéristiques URL et un manifeste local avec les checksums réellement observés :

```bash
python scripts/prepare_dataset.py
# Chemins personnalisés :
python scripts/prepare_dataset.py --raw-csv data/raw/PhiUSIIL.csv --features-csv data/processed/url_features_all.csv --manifest reports/dataset_manifest.json

# Relancer l'expérience avancée (coûteux; dépendances séparées) :
pip install -r requirements-research.txt
python -m src.research.advanced_models.experiment_runner

# Entraîner les expériences URL et hôte :
python -m src.train --experiment C
python -m src.train --experiment D
```

Le manifeste documente le fichier exact fourni et les features calculées ; il ne certifie pas
la provenance du CSV. Une exécution avancée écrit aussi `reports/advanced/run_metadata.json`
avec versions logicielles, paramètres, empreintes des splits et checksums des artefacts.
Le runner compare les modèles de façon appariée par hôte (différence de Brier moyen), avec
IC bootstrap à 95 %, test exact des signes et correction de Holm ; ces résultats restent
internes au même split PhiUSIIL et ne mesurent pas la généralisation externe.

Les métriques du tableau ci-dessous proviennent des CSV `reports/tables/test_metrics_*.csv`
(RandomForest, seuil standard 0,5). Elles décrivent uniquement le split interne documenté de
PhiUSIIL : aucune validation indépendante ou temporelle n'est disponible. Le biais de collecte
du jeu limite toute conclusion sur sa généralisation en production.

## 5. Prédiction & Explicabilité SHAP en Ligne de Commande (CLI)

```bash
# Prédiction en mode texte
python scripts/demo_predict.py "https://www.example.com/login"

# Prédiction structurée JSON pour intégration API
python scripts/demo_predict.py "https://www.example.com/login" --json

# Explication locale SHAP (décomposition additive f(x) = base + sum(shap))
python -c "from src.explain import explain_url; res = explain_url('http://paypal-security-update.com/login', experiment='C'); print(f'Proba: {res[\"predicted_proba\"]:.4f}, Base: {res[\"base_value\"]:.4f}'); print('Top facteurs phishing:', res['top_phishing_factors'][:3])"
```

### Usage de l'API REST `/api/explain`

L'application Flask expose l'explicabilité TreeSHAP via un endpoint JSON dédié :

```bash
curl -X POST http://localhost:5000/api/explain \
     -H "Content-Type: application/json" \
     -d '{"url": "http://paypal-security-update.com/login", "experiment": "C"}'
```

Le retour inclut la probabilité prédite, la valeur de base $\mathbb{E}[f(x)]$, la somme des valeurs de Shapley, la liste signée des facteurs de risque et des facteurs rassurants, ainsi que le tracé Waterfall en image base64 (`plot_base64`).

---

## 6. Arborescence du Dépôt

```
PROJ-IASD01/
├── AUDIT.md                        ← Audit complet initial et matrice de notation
├── MEMBER_TASKS.md                 ← Cahier des charges exclusif membre IASD15
├── COMMIT_PLAN.md                  ← Plan d'exécution des commits atomiques
├── requirements.txt                ← Dépendances Python certifiées
├── .gitignore                      ← Règles d'exclusion des artéfacts et logs
├── README.md                       ← Documentation principale
│
├── docs/
│   ├── Rapport_Phishing_IASD01_LaTeX.pdf         ← Mémoire académique officiel (74 pages)
│   ├── Rapport_Phishing_IASD01_LaTeX_sources.zip ← Archive autonome Overleaf
│   ├── latex/                      ← Sources LaTeX modulaires, BibLaTeX & build_tables.py
│   ├── captures/                   ← 26 captures réelles de l'application Web
│   ├── diagrams/                   ← 7 diagrammes d'architecture et CRISP-DM
│   └── *.md                        ← Guides techniques et audits documentaires
│
├── src/
│   ├── config.py                   ← Paramètres, seuils et taxonomie des features
│   ├── data_loader.py              ← Chargement et déduplication (425 doublons)
│   ├── split.py                    ← GroupShuffleSplit & GroupKFold par hôte
│   ├── preprocessing.py            ← ColumnTransformer + Pipeline scellé et joblib
│   ├── build_features.py           ← Extraction et persistance URL_ONLY
│   ├── url_features.py             ← Descripteurs lexicaux temps réel et mots suspects
│   ├── train.py                    ← Entraînement et validation croisée
│   ├── evaluate.py                 ← Métriques (F1, PR-AUC, ROC-AUC, confusion)
│   └── predict.py                  ← Moteur d'inférence sécurisé hors-ligne
│
├── models/
│   ├── best_model_A.joblib         ← Pipeline complet Exp. A (50 features + TLD)
│   ├── best_model_B.joblib         ← Pipeline Exp. B (44 features + TLD)
│   ├── best_model_B_prime.joblib   ← Pipeline Exp. B' (38 features sans TLD)
│   ├── best_model_C.joblib         ← Pipeline Champion Exp. C (18 URL_ONLY)
│   ├── best_model_D.joblib         ← Pipeline Exp. D (Host features)
│   └── model_metadata_*.json       ← Métadonnées complètes et hyperparamètres
│
├── reports/
│   ├── figures/                    ← 26 figures EDA, résultats, calibration & SHAP
│   └── tables/                     ← 62 tests formels, métriques, calibration & audits CSV
│
├── scripts/
│   └── demo_predict.py             ← CLI interactif de démonstration
│
├── delivery_ml/
│   └── MANIFEST_SHA256.csv         ← Manifeste d'intégrité cryptographique
│
├── notebooks/
│   ├── 01_inspection.ipynb         ← Inspection et nettoyage du dataset
│   └── 02_eda_statistiques.ipynb   ← EDA approfondie et tests statistiques
│
├── tests/
│   ├── test_data_leakage.py        ← Suite de validation anti-fuite de données
│   ├── test_build_features.py      ← Tests du générateur de features
│   ├── test_url_features.py        ← Tests des descripteurs lexicaux
│   ├── test_delivery_ml.py         ← Tests d'intégrité de la livraison
│   └── ...                         ← Tests unitaires modulaires
│
└── webapp/
    ├── webapp/
    │   ├── app.py                  ← Serveur Flask avec les 4 volets et API
    │   ├── services.py             ← Couche logique et traitement par lot CSV
    │   ├── templates/              ← Templates Jinja2 des volets interactifs
    │   └── static/                 ← Assets locaux autonomes (CSS, Chart.js)
    └── tests/
        └── test_webapp.py          ← Suite de 57 tests de l'application web
```

---

## 7. Résultats documentés (split interne PhiUSIIL)

| Expérience | Features | Autonomie Réseau | F1-Score | PR-AUC | Modèle Retenu | Statut de Déploiement |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Exp. A** | 50 | Non (variables de page requises) | 1.0000 | 1.0000 | RandomForest (100 arbres) | Référence, non prédictible depuis URL seule |
| **Exp. B** | 44 | Non (variables de page requises) | 0.9999 | 1.0000 | RandomForest (200 arbres) | Sensibilité |
| **Exp. B′** | 38 | Non (variables de page requises) | 0.9994 | 1.0000 | RandomForest (200 arbres) | Sensibilité |
| **Exp. C** | **18 URL_ONLY** | **Oui, hors ligne** | **0.9936** | **0.9979** | **RandomForest (200 arbres)** | Prédiction depuis URL |
| **Exp. D** | 10 Host_ONLY | Oui, hôte uniquement | 0.7404 | 0.8585 | RandomForest (200 arbres) | Analyse de domaine |

Les rapports détaillés et protocoles scientifiques sont dans `docs/` et `reports/`.
Le README décrit l'utilisation du logiciel, pas les conclusions scientifiques. Les
comparaisons entre modèles ne disposent pas encore d'une validation indépendante.
L'absence de fichier `LICENSE` signifie qu'aucune licence de réutilisation n'est déclarée ;
le choix revient aux détenteurs des droits (`IASD01`, `IASD15`, `SIAD14`, `SIAD19`, `SIAD20`).

### Nouvelles analyses complémentaires (`src/ml_benchmark.py`, `src/analytics.py`, `src/explain.py`)
- **Benchmark étendu `GridSearchCV` ($K=5$) :** en Exp. C (18 variables URL), `HistGradientBoosting` atteint `PR-AUC = 0.998236`, `F1 = 0.994128`, `Brier = 0.004341` et `5.63 ms` de latence unitaire (`0.21 Mo` sur disque), devant `RandomForest` champion scellé (`PR-AUC = 0.997916`, `F1 = 0.993650`, `106.36 ms`). Aucun modèle Deep Learning ni LLM n'est utilisé.
- **Étalonnage probabiliste OOF :** la régression isotonique hors-pli réduit l'ECE test de `RandomForest` Exp. C de `0.00389` à `0.00059` (-84,7 %).
- **Validation statistique formelle :** `62` tests d'hypothèses (Shapiro-Wilk, D'Agostino-Pearson $K^2$, Levene, Kruskal-Wallis $H$, ANOVA, Mann-Whitney $U$, $\chi^2$) avec corrections exactes Bonferroni ($m=62$) et Benjamini-Hochberg FDR.
- **Audit de sensibilité `Host` vs Domaine Enregistrable PSL (`eTLD+1`) :** met en évidence `1 559` domaines partagés sous split `Host` ; Exp. C reste stable (`0.997916` → `0.997905`), tandis que Exp. D cède `-2.91` pts de PR-AUC (`0.8585` → `0.8295`).

---

## 8. Méthodologie, Documentation et Équipe

### Documentation technique modulaire
- [Mémoire Académique Officiel PDF (`docs/Rapport_Phishing_IASD01_LaTeX.pdf`, 74 pages)](docs/Rapport_Phishing_IASD01_LaTeX.pdf) | [Sources LaTeX (`docs/latex/main.tex`)](docs/latex/main.tex) | [Archive Overleaf](docs/Rapport_Phishing_IASD01_LaTeX_sources.zip)
- [Guide de compilation LaTeX (`docs/latex/README.md`)](docs/latex/README.md) · [Audit scientifique du rapport (`docs/latex/AUDIT_REPORT.md`)](docs/latex/AUDIT_REPORT.md) · [Traçabilité (`docs/latex/TRACEABILITY.md`)](docs/latex/TRACEABILITY.md)
- [Architecture Technique (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md) · [Installation (`docs/INSTALLATION.md`)](docs/INSTALLATION.md) · [Guide Utilisateur (`docs/USER_GUIDE.md`)](docs/USER_GUIDE.md)
- [Méthodologie ML (`docs/ML_METHODOLOGY.md`)](docs/ML_METHODOLOGY.md) · [Explicabilité TreeSHAP (`docs/EXPLAINABILITY.md`)](docs/EXPLAINABILITY.md)
- [API REST (`docs/API.md`)](docs/API.md) · [Tests & CI (`docs/TESTING.md`)](docs/TESTING.md) · [Sécurité & Limites (`docs/SECURITY_AND_LIMITATIONS.md`)](docs/SECURITY_AND_LIMITATIONS.md)
- [Journal des modifications (`CHANGELOG.md`)](CHANGELOG.md) · [Contribution (`CONTRIBUTING.md`)](CONTRIBUTING.md)

### Équipe PROJ-IASD01 (anonymat académique strict)
- **Membres :** `IASD01` (Leader), `IASD15`, `SIAD14`, `SIAD19`, `SIAD20`.
- **Conformité du cours vérifiée :** ≥ 10 000 observations (`235 370`), ≥ 10 attributs (`50` / `18` / `10`), ≥ 2 tests statistiques (`62` tests formels), `GridSearchCV` + `GroupKFold(K=5)`, aucun Deep Learning ni LLM, reproductibilité et mention transparente des outils IA dans le rapport.

- **Hermétisme strict :** Toutes les transformations (standardisation `StandardScaler`, regroupement `TLDGrouper`, encodage `OneHotEncoder`, transformation `log1p`) sont isolées **à l'intérieur du pipeline scikit-learn** et ajustées exclusivement sur le partitionnement d'entraînement.
- **Découpage par Hôte :** Aucun nom d'hôte (`Host`) n'est partagé entre entraînement et test (`GroupShuffleSplit` et `GroupKFold` par hôte), prévenant la mémorisation directe d'hôtes identiques (complété par un audit de sensibilité `eTLD+1` via PSL).
- **Validation Statistique :** les tests rapportés portent sur ce corpus et ne prouvent pas la généralisation à d'autres sources ou périodes.

## 9. Conteneur et exposition réseau

Construire et exécuter le serveur WSGI générique (Gunicorn) :

```bash
docker build -t phishguard .
docker run --rm -p 8000:8000 phishguard
```

Le port (`PHISHGUARD_PORT`), nombre de workers (`WEB_CONCURRENCY`) et délais
(`GUNICORN_TIMEOUT`, `GUNICORN_GRACEFUL_TIMEOUT`) sont configurables. Les logs d'accès et
d'erreur vont sur stdout/stderr ; `/health` est le healthcheck. Les imports CSV ont une
limite applicative de taille et de nombre de lignes.

Cette configuration ne met en place ni authentification ni rate limiting. Avant toute
exposition publique, choisissez et configurez ces protections au niveau applicatif ou d'un
reverse proxy/API gateway, puis définissez le secret, TLS, alerting et politique de mise à jour
des images selon votre environnement. Cette image générique ne constitue pas une homologation
production. Aucune licence n'est ajoutée automatiquement : elle reste à décider explicitement.
