# Guide d'Installation et de Reproductibilité — PROJ-IASD01

## 1. Prérequis système
- **Python** : `3.11+` (testé et validé sous Windows 11 avec Python `3.14.2` et Linux Ubuntu CI avec Python `3.12`).
- **RAM recommandée** : 4 Go minimum (8 Go recommandés pour `ml_benchmark.py` et `analytics.py`).
- **Espace disque** : ~500 Mo pour le code, les modèles `.joblib` et le dataset CSV décompressé.

## 2. Installation des dépendances

```bash
# 1. Cloner ou se placer à la racine du dépôt
cd C:\Users\PC\Desktop\MAJ_DATA_mining

# 2. (Optionnel) Créer un environnement virtuel isolé
python -m venv .venv
# Windows PowerShell : .\.venv\Scripts\Activate.ps1
# Linux / macOS      : source .venv/bin/activate

# 3. Installer les dépendances exactes
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Vérification rapide de la compilation des sources :
```bash
python -m compileall -q src scripts webapp
```

## 3. Mise en place du jeu de données (optionnelle pour l'inférence Web)
Les modèles entraînés (`models/*.joblib`) et les tables agrégées (`reports/tables/*.csv`) sont déjà fournis pour exécuter l'application Web et les prédictions hors-ligne immédiatement.

Pour ré-exécuter les scripts d'extraction, d'analyse EDA ou de benchmark complet depuis les données brutes :
1. Télécharger **PhiUSIIL Phishing URL Dataset** (UCI Machine Learning Repository, ID 967).
2. Extraire `PhiUSIIL_Phishing_URL_Dataset.csv` (235 795 lignes, 56 colonnes) dans `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv`.
3. Régénérer les matrices prétraitées :
```bash
python -m src.build_features --set all -v
```
Cela produit `data/processed/url_features_all.csv` (`235 370 × 24`) et `data/processed/host_features_all.csv` (`235 370 × 16`).

## 4. Commandes de reproduction des analyses et modèles

```bash
# Audit statistique complet (qualité, 62 tests formels, figures EDA réelles)
python -m src.analytics

# Benchmark étendu GridSearchCV (HGB, ExtraTrees, RF), calibration OOF & audit PSL
python -m src.ml_benchmark

# Importance globale TreeSHAP sur échantillon test (n=500) pour Exp. C et D
python -c "from src.explain import compute_and_save_global_shap; compute_and_save_global_shap(500)"
```

## 5. Lancement de l'application Web PhishGuard

```bash
python webapp/webapp/app.py
```
Ouvrir ensuite `http://127.0.0.1:5000` dans un navigateur. Les variables d'environnement optionnelles sont `PHISHGUARD_HOST` (défaut `127.0.0.1`), `PHISHGUARD_PORT` (défaut `5000`) et `PHISHGUARD_DEBUG` (`0` ou `1`).
