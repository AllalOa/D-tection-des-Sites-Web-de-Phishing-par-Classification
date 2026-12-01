# Guide Utilisateur — PhishGuard (PROJ-IASD01)

## 1. Utilisation de l'application Web PhishGuard

Lancer le serveur :
```bash
python webapp/webapp/app.py
```

Pages disponibles sur `http://127.0.0.1:5000` :
- **Dashboard (`/`)** : synthèse globale du corpus PhiUSIIL (235 370 URLs), KPI des 5 protocoles (`A`, `B`, `B'`, `C`, `D`) et rappel méthodologique sur la règle de préfixe.
- **1. Contrôle Qualité (`/quality`)** : dédoublonnage (-425 lignes), exhaustivité sur 56 colonnes, taxonomie exacte (`18 + 26 + 6 + 6 = 56`), audit de cohérence Train vs Hors-Ligne (`12 RECALC`, `6 CSV_ONLY`, `32 Page/Dérivées`), top 12 outliers IQR et paires colinéaires ($|\rho| \ge 0{,}85$).
- **2. EDA Interactive (`/eda`)** : galerie de 15 figures scientifiques filtrables par thème (Univarié, Bivarié, Catégoriel, Corrélations, Tests Stats, Biais & Limites, Modélisation & SHAP).
- **3. Validation Statistique (`/statistiques`)** : tableau filtrable des **62 tests formels** (Shapiro-Wilk, D'Agostino-Pearson $K^2$, Levene, Kruskal-Wallis $H$, ANOVA, Mann-Whitney $U$, $\chi^2$) avec $H_0$/$H_1$, taille d'échantillon, p-value brute, Bonferroni et BH-FDR.
- **4. Benchmark & Lot (`/benchmark`)** :
  - Tableau comparatif réel des baselines et modèles `GridSearchCV` (avec graphique Chart.js et scores de calibration OOF).
  - Formulaire d'inférence par lot CSV (jusqu'à 500 URLs, choix Exp. C ou D, barre de filtrage URL/verdict, export CSV).
- **Tester une URL (`/predict`)** : classification temps réel (Exp. C ou D, seuil standard ou `high_precision` en Exp. D), extraction des descripteurs et explicabilité locale **TreeSHAP** (graphique Waterfall cumulatif, score brut vs risque calibré isotonique, résumé en langage naturel).
- **Protocoles A à D (`/experiments`)** et **Évaluation détaillée (`/evaluation/<exp>`)** : matrices de confusion, courbes PR/ROC et apprentissage, `leave-one-TLD-out`, sous-groupes G1/G2, importance globale TreeSHAP et analyse FP/FN.
- **Biais & Limites (`/limites`)** : raccourci `https://www.`, sous-groupes G1/G2, audit `Host` vs `RegistrableDomain_PSL` (1 559 domaines partagés).

## 2. Utilisation en ligne de commande (CLI)

```bash
# Prédire une URL unique avec Exp. C
python -m src.predict "https://www.python.org" -e C

# Prédire un nom d'hôte avec Exp. D
python -m src.predict "secure-banking-alert.xyz" -e D --threshold high_precision

# Explication SHAP locale rapide
python -c "import json; from src.explain import explain_url; r=explain_url('https://www.python.org'); print(r['human_summary'])"
```
