# PROJ-IASD01 — Détection des Sites Web de Phishing par Classification Supervisée, Calibration Probabiliste et Explicabilité TreeSHAP

**Mémoire Technique et Rapport Académique Final — Cycle Complet CRISP-DM**  
**Module :** Data Mining & Fouille de Données  
**Code Projet :** `PROJ-IASD01` (Application **PhishGuard**)  
**Équipe (anonymat académique strict) :** `IASD01` (Leader), `IASD15`, `SIAD14`, `SIAD19`, `SIAD20`  
**Jeu de données :** PhiUSIIL Phishing URL Dataset (UCI Machine Learning Repository, ID 967)  
**Branche de consolidation :** `feature/siad14-improvements` · **Année universitaire :** 2025–2026

---

## Résumé (Français)

Le hameçonnage (*phishing*) demeure l'un des principaux vecteurs initiaux d'intrusion informatique, exploitant des URLs trompeuses et des pages web imitant des services légitimes. Ce mémoire présente la conception, l'évaluation scientifique rigoureuse et le déploiement de **PhishGuard** (`PROJ-IASD01`), un système de classification supervisée dédié à la détection **strictement passive et hors-ligne** des URLs malveillantes, fondé exclusivement sur des méthodes classiques de *Data Mining* et de *Machine Learning* tabulaire (sans aucun réseau de neurones profond ni grand modèle de langage).

À partir des `235 795` observations brutes du corpus **PhiUSIIL** (`56` colonnes, `0` valeur manquante), le prétraitement élimine `425` doublons stricts d'URL pour aboutir à `235 370` instances uniques (`57,29 %` légitimes, `42,71 %` phishing) réparties sur `219 094` hôtes distincts. Cinq protocoles expérimentaux hiérarchisés (`A`, `B`, `B'`, `C`, `D`) sont évalués sous séparation étanche groupée par hôte (`GroupShuffleSplit` : `188 492` entraînement / `46 878` test) et validation croisée `GroupKFold(K=5)` optimisée par `GridSearchCV`. En inférence purement lexicale sans accès réseau, le modèle **Expérience C** (`18` descripteurs `URL_ONLY`) atteint avec le champion scellé `RandomForest` (`200` arbres, `max_depth=20`) une `PR-AUC` de `0,9979` (`F1 = 0,9936`), tandis que `HistGradientBoosting` (`GridSearchCV`) atteint `PR-AUC = 0,998236` (`F1 = 0,994128`, `Brier = 0,004341`) avec une latence unitaire de `5,63 ms` (`19×` plus rapide) et une empreinte disque de `0,21 Mo` (`146×` plus légère). L'étalonnage probabiliste hors-pli (Régression Isotonique OOF) réduit l'erreur de calibration attendue (`ECE`) de `0,003886` à `0,000594` sur `RandomForest` et de `0,002154` à `0,000538` sur `HistGradientBoosting` sur le jeu de test indépendant.

L'analyse critique met toutefois en évidence des biais structurels déterminants : `100 %` des URLs légitimes de PhiUSIIL débutent par `https://www.` sans chemin ni paramètres, ce qui permet à une règle triviale d'atteindre `F1 = 0,9880` mais provoque une chute de `PR-AUC` à `0,5521` (`RF`) et `0,5852` (`HistGB`) sur le sous-groupe nu `G2`, ainsi qu'une sensibilité élevée (`63,3 %` de bascule) lors de l'ajout ou du retrait d'un slash final sur les racines. Des études d'ablation, des tests de sensibilité syntaxique, un audit multi-splits par domaine enregistrable `RegistrableDomain_PSL` (`eTLD+1`), `62` tests statistiques formels avec double correction Bonferroni/BH-FDR et une analyse de sensibilité sur `219 094` hôtes uniques documentent précisément ces limites. Enfin, l'application Web Flask **PhishGuard** intègre les deux moteurs (`RandomForest` et `HistGradientBoosting`), un module **TreeSHAP** corrigé pour l'alignement réel du `ColumnTransformer` (en espace probabilité et log-odds, $\epsilon < 10^{-4}$), et une suite de validation dépassant `420` tests automatisés.

**Mots-clés :** Détection de phishing, Data Mining, Classification supervisée, PhiUSIIL, Prévention des fuites de données, Public Suffix List, Calibration probabiliste, TreeSHAP, Cybersécurité défensive.

---

## Abstract (English)

Phishing remains one of the primary initial-access vectors in cyberattacks, relying on deceptive URLs and counterfeit web pages. This thesis presents the design, rigorous scientific evaluation, and deployment of **PhishGuard** (`PROJ-IASD01`), a supervised classification system for **strictly passive, offline** phishing URL detection built solely with classical *Data Mining* and tabular *Machine Learning* algorithms (excluding any Deep Learning or Large Language Model classifiers).

Starting from `235,795` raw observations in the **PhiUSIIL** dataset (`56` columns, zero missing values), deduplication removes `425` exact URL duplicates, yielding `235,370` unique instances (`57.29%` legitimate, `42.71%` phishing) spanning `219,094` distinct hosts. Five hierarchical experimental protocols (`A`, `B`, `B'`, `C`, `D`) are evaluated under strict host-grouped splitting (`GroupShuffleSplit`: `188,492` train / `46,878` test) and 5-fold `GroupKFold` cross-validation tuned via `GridSearchCV`. Using purely lexical features without network requests, **Experiment C** (`18` `URL_ONLY` features) achieves `PR-AUC = 0.9979` (`F1 = 0.9936`) with the frozen `RandomForest` champion (`200` trees, `max_depth=20`), whereas `HistGradientBoosting` (`GridSearchCV`) reaches `PR-AUC = 0.998236` (`F1 = 0.994128`, `Brier = 0.004341`) with `5.63 ms` single-URL latency (`19×` faster) and `0.21 MB` model size (`146×` smaller). Out-of-fold isotonic calibration lowers test Expected Calibration Error (`ECE`) from `0.003886` to `0.000594` for `RandomForest` and from `0.002154` to `0.000538` for `HistGradientBoosting`, confirmed on an independent OOF holdout split.

Critical auditing exposes strong structural collection biases in PhiUSIIL: `100%` of legitimate URLs start with `https://www.` without paths or query strings, enabling a trivial prefix rule to reach `F1 = 0.9880` while `PR-AUC` drops to `0.5521` (`RF`) and `0.5852` (`HistGB`) on the bare root subgroup `G2`, with `63.3%` prediction flips under trailing-slash perturbations. Feature ablation, syntactic sensitivity tests, 5-seed `Host` vs `RegistrableDomain_PSL` (`eTLD+1`) generalization audits, `62` formal statistical tests (Bonferroni & BH-FDR corrected), and unique-host (`219,094`) sensitivity checks thoroughly quantify these bounds. The **PhishGuard** Flask application exposes both models alongside a **TreeSHAP** engine fixed for exact `ColumnTransformer` feature alignment ($\epsilon < 10^{-4}$) and validated by over `420` automated tests and headless browser checks.

**Keywords:** Phishing detection, Data Mining, Supervised classification, PhiUSIIL, Data leakage prevention, Public Suffix List, Probability calibration, TreeSHAP, Defensive cybersecurity.

---

## Liste des Abréviations

| Sigle | Signification |
|---|---|
| **ANOVA** | *Analysis of Variance* (Analyse de variance à un facteur) |
| **AP / PR-AUC** | *Average Precision* / Aire sous la courbe Précision-Rappel |
| **BH-FDR** | Correction de Benjamini-Hochberg (*False Discovery Rate*) |
| **CART** | *Classification and Regression Trees* |
| **CRISP-DM** | *Cross-Industry Standard Process for Data Mining* |
| **CSP** | *Content Security Policy* |
| **DOM / HTML** | *Document Object Model* / *HyperText Markup Language* |
| **ECE** | *Expected Calibration Error* (Erreur de calibration attendue) |
| **EDA** | *Exploratory Data Analysis* (Analyse exploratoire des données) |
| **eTLD+1** | *Effective Top-Level Domain + 1 label* (Domaine enregistrable PSL) |
| **FN / FP** | Faux Négatif / Faux Positif |
| **FNR / FPR** | *False Negative Rate* / *False Positive Rate* |
| **FWER** | *Family-Wise Error Rate* (Taux d'erreur par famille) |
| **GBDT / HGB** | *Gradient Boosted Decision Trees* / *HistGradientBoostingClassifier* |
| **IQR** | *Interquartile Range* (Écart interquartile $Q_3 - Q_1$) |
| **KNN** | *k-Nearest Neighbors* (k plus proches voisins) |
| **OOF** | *Out-of-Fold* (Prédictions hors-pli de validation croisée) |
| **PSL** | *Public Suffix List* |
| **RF / ET** | *RandomForestClassifier* / *ExtraTreesClassifier* |
| **ROC-AUC** | Aire sous la courbe *Receiver Operating Characteristic* |
| **SHAP** | *SHapley Additive exPlanations* |
| **SSRF** | *Server-Side Request Forgery* |
| **SVM / SVC** | *Support Vector Machine* / *Support Vector Classifier* |
| **TLD** | *Top-Level Domain* (Extension de premier niveau) |
| **TN / TP** | Vrai Négatif / Vrai Positif |
| **XAI** | *Explainable Artificial Intelligence* (IA Explicable) |

---

## Chapitre 1 — Introduction Générale, Contexte et Problématique

### 1.1 Contexte de la cybersécurité défensive
L'hameçonnage (*phishing*) constitue aujourd'hui l'une des menaces les plus répandues contre les particuliers, les établissements bancaires et les infrastructures critiques. Contrairement aux vulnérabilités logicielles pures, le phishing cible directement le facteur humain en combinant ingénierie sociale et usurpation technique d'identité numérique (typosquattage de domaines, multiplication de sous-domaines imitant des marques légitimes, emploi d'adresses IP brutes ou d'obfuscation par encodage pourcentage `%xx`). Dans une chaîne d'attaque moderne, la compromission initiale débute fréquemment par un simple clic sur une URL malveillante transmise par courrier électronique, messagerie instantanée ou moteur de recherche.

Face au volume massif de nouveaux domaines enregistrés quotidiennement et à la durée de vie parfois très brève des campagnes malveillantes (quelques heures), les mécanismes défensifs traditionnels fondés uniquement sur des listes de blocage statiques (*blocklists*) accusent un retard structurel face aux attaques dites *zero-hour*. L'apprentissage automatique supervisé (*Machine Learning*) offre une réponse complémentaire en modélisant des motifs statistiques et lexicaux discriminants généralisables à des URLs inédites.

### 1.2 Problématique scientifique et contrainte d'analyse passive
L'utilisation du Machine Learning pour la détection d'URLs de phishing se heurte toutefois à une tension fondamentale entre **pouvoir discriminant apparent** et **contraintes opérationnelles de sécurité** :
1. **Risque lié au téléchargement actif du contenu HTML** : de nombreux jeux de données académiques — dont PhiUSIIL — incluent des variables extraites du DOM de la page cible (nombre de lignes de code, formulaires de mot de passe, liens externes, balises sociales). Or, en production, visiter automatiquement une URL suspecte depuis un serveur d'analyse expose l'infrastructure défensive à des attaques *drive-by download*, à des redirections malveillantes, à l'exploitation de failles de parseurs HTML, à du *SSRF* (*Server-Side Request Forgery*) ou encore au signalement actif à l'attaquant qu'une cible a inspecté son lien (via jetons de suivi).
2. **Biais de collecte des corpus statiques** : les URLs de phishing collectées a posteriori sont souvent déjà hors-ligne ou bloquées par les hébergeurs au moment de l'extraction HTML, créant des artefacts massifs (pages vides) dans les variables DOM. De même, les sources légitimes (listes de sites populaires ou pages d'accueil normalisées) peuvent introduire des raccourcis syntaxiques triviaux (par exemple l'omniprésence du préfixe `https://www.` sans chemin).
3. **Opacité décisionnelle et étalonnage des scores** : un analyste de centre opérationnel de sécurité (SOC) ne peut exploiter efficacement une alerte binaire sans savoir *quelles caractéristiques* ont motivé la décision, ni sans disposer d'un score calibré distinguant une suspicion modérée d'une certitude critique.

La **question scientifique centrale** étudiée dans ce mémoire est la suivante :
> *Dans quelle mesure des classifieurs tabulaires classiques entraînés exclusivement sur des descripteurs lexicaux passifs extraits de la chaîne d'URL (sans aucune requête réseau) peuvent-ils égaler les performances des modèles exploitant le contenu HTML, tout en conservant une calibration probabiliste fiable, une explicabilité locale mathématiquement exacte par TreeSHAP et une robustesse mesurable face aux biais structurels du jeu de données ?*

### 1.3 Objectifs du projet et cahier des charges académique
Le projet **PROJ-IASD01** vise à concevoir, auditer et livrer une solution complète répondant simultanément aux exigences de l'ingénierie logicielle et aux critères académiques stricts du cours :
- **Volume et richesse des données** : traiter un corpus dépassant largement $10\,000$ observations (`235 370` URLs uniques) et $10$ attributs (`50` variables numériques brutes, `18` descripteurs `URL_ONLY`, `10` descripteurs `HOST_ONLY`).
- **Absence de fuite de données (*Zero Data Leakage*)** : imposer un découpage train/test et une validation croisée ($K \ge 5$) groupés par hôte, complétés par un audit au niveau du domaine enregistrable `eTLD+1`.
- **Rigurosité statistique** : valider les choix de représentation et la séparabilité des classes par au moins deux tests statistiques formels (`62` tests exécutés avec corrections de comparaisons multiples et analyse de sensibilité par hôte unique).
- **Optimisation et nature des modèles** : recourir à `GridSearchCV` sur des algorithmes classiques de Machine Learning tabulaire, à l'exclusion stricte de tout modèle Deep Learning ou LLM.
- **Explicabilité et interface Web** : intégrer un moteur **TreeSHAP** vérifié dans une application Web ergonomique (**PhishGuard**), sécurisée par une politique CSP stricte et couverte par une suite complète de tests automatisés.
- **Anonymat strict** : n'utiliser que les codes étudiants officiels (`IASD01`, `IASD15`, `SIAD14`, `SIAD19`, `SIAD20`) dans l'ensemble des livrables.

### 1.4 Organisation du rapport
Les chapitres 2 et 3 posent l'état de l'art et le cadre méthodologique CRISP-DM. Les chapitres 4 à 7 détaillent le jeu de données PhiUSIIL, sa préparation, son analyse exploratoire et la validation statistique formelle. Les chapitres 8 à 13 couvrent les protocoles expérimentaux `A..D`, la théorie des algorithmes, le benchmark `GridSearchCV`, la calibration probabiliste, les études d'ablation/robustesse et l'explicabilité TreeSHAP. Les chapitres 14 à 18 décrivent l'architecture logicielle de PhishGuard, son implémentation, sa présentation illustrée par 26 captures haute résolution, la stratégie QA/DevOps et l'analyse de sécurité. Enfin, les chapitres 19 et 20 fournissent le guide complet de reproductibilité et la traçabilité anonyme de l'équipe, suivis de la conclusion, de la bibliographie IEEE et des annexes techniques.

---

## Chapitre 2 — État de l'Art et Fondements Théoriques

### 2.1 Définition et typologie des menaces de phishing
Le phishing repose sur la création d'un artefact numérique (page web, lien hypertexte) imitant visuellement ou sémantiquement une entité de confiance afin d'extorquer des identifiants, des données bancaires ou des jetons d'authentification. Au niveau de l'URL (*Uniform Resource Locator*), les attaquants déploient plusieurs techniques répertoriées :
- **Usurpation de marque en sous-domaine** : insertion de mots-clés légitimes dans les sous-domaines (ex. `secure-paypal-login.suspicious-site.xyz`), le domaine enregistrable réel étant contrôlé par l'attaquant.
- **Typosquattage et homoglyphes** : substitution de caractères, ajout de tirets (`-`) ou utilisation d'extensions TLD peu coûteuses ou faiblement modérées.
- **Obfuscation syntaxique et IP brutes** : emploi d'adresses IPv4/IPv6 dans le champ `netloc` à la place d'un nom de domaine, ou encodage hexadécimal `%xx` pour masquer des chemins ou paramètres de redirection.
- **Paramétrage complexe** : URLs longues comportant de nombreux séparateurs (`?`, `=`, `&`), jetons de session ou URLs imbriquées en paramètre de redirection.

### 2.2 Approches traditionnelles de détection
Historiquement, la défense contre le phishing s'est appuyée sur deux mécanismes complémentaires :
1. **Listes de blocage (*Blocklists*) et listes d'autorisation** : des services collaboratifs comme PhishTank, OpenPhish ou Google Safe Browsing maintiennent des répertoires d'URLs signalées. Leur précision est très élevée sur les menaces connues, mais leur rappel est nul face aux URLs fraîchement générées (*zero-hour phishing*), d'autant que les campagnes automatisées génèrent des sous-domaines uniques par victime.
2. **Règles heuristiques expertes** : des filtres fondés sur des seuils manuels (présence d'une adresse IP, longueur excessive, mots-clés sensibles) détectent les cas triviaux mais manquent de souplesse face aux combinaisons non linéaires de signaux faibles et génèrent de nombreux faux positifs si les poids ne sont pas appris sur données réelles.

### 2.3 Machine Learning supervisé sur descripteurs d'URL et de page
Pour pallier la rigidité des heuristiques, la littérature en fouille de données distingue trois familles de descripteurs :
- **Descripteurs purement lexicaux (`URL-based`)** : longueurs, comptages et ratios de caractères, structure des sous-domaines, présence de HTTPS, obfuscation. Leur avantage majeur est un coût de calcul inférieur à la milliseconde et une exécution **100 % hors-ligne** sans aucun contact réseau [3, 4].
- **Descripteurs de contenu HTML/DOM (`Page-based`)** : structure du document, présence de formulaires de mot de passe, liens externes, balises méta et scripts. Ils apportent un fort pouvoir discriminant lorsque le site est actif, mais exigent une requête HTTP risquée et sensible au *cloaking* (pages affichant un contenu bénin aux robots d'inspection).
- **Descripteurs d'infrastructure (`Host / DNS / WHOIS`)** : âge du domaine, enregistrements DNS, certificats TLS. Efficaces, mais dépendants de requêtes réseau externes introduisant de la latence et des points de défaillance.

### 2.4 Travaux scientifiques de référence et positionnement de PROJ-IASD01
Le jeu de données retenu dans ce projet, **PhiUSIIL**, a été introduit et analysé par Prasad et Chandra [1], démontrant l'apport conjoint de caractéristiques lexicales et structurelles de pages web ainsi que d'indices de similarité. Plus largement, les études de Sahingoz et al. [3] et Verma et Das [4] soulignent la pertinence des forêts aléatoires et des méthodes ensemblistes sur des descripteurs lexicaux rapides, tout en mettant en garde contre les biais de représentativité et le *data leakage* [8] lors du partitionnement aléatoire naïf d'URLs partageant un même domaine.

| Étude / Approche | Type de descripteurs | Modèles évalués | Forces principales | Limites identifiées |
|---|---|---|---|---|
| **Prasad & Chandra (2023) — PhiUSIIL [1]** | URL + HTML/DOM + Dérivées (`50+` vars) | Ensembles & classifieurs ML classiques | Corpus massif (`235 795` URLs), riche taxonomie DOM | Nécessite le téléchargement HTML ; fort biais `https://www.` et pages vides |
| **Sahingoz et al. (2019) [3]** | Descripteurs lexicaux URL + NLP | RandomForest, SVM, arbres | Inférence rapide indépendante du réseau et de la langue | Sensibilité à l'évolution des schémas d'URL et longueur |
| **Approche hybride URL + HTML (Exp. A/B/B' de PROJ-IASD01)** | `50`, `44` ou `38` descripteurs | `RandomForest`, `CART`, `SVM`, `LR` | Séparation quasi parfaite sur PhiUSIIL (`PR-AUC ≥ 0,9999`) | Non déployable hors-ligne ; exploite l'artéfact des pages mortes (`LineOfCode ≤ 20`) |
| **Approche passive pure (Exp. C & D de PROJ-IASD01)** | **`18 URL_ONLY`** (C) / **`10 HOST_ONLY`** (D) | **`RandomForest`, `HistGradientBoosting`, `ExtraTrees`** | **0 requête réseau**, latence `5,6 ms` (HGB), calibration OOF + TreeSHAP exact | Chute sur sous-groupe nu `G2` (`PR-AUC = 0,585` HGB / `0,552` RF) |

*Tableau 1 — Positionnement comparatif de PROJ-IASD01 face aux approches documentées dans la littérature.*

### 2.5 Explicabilité en cybersécurité (XAI) et calibration
Dans un contexte défensif, une prédiction sans explication est difficilement exploitable par un opérateur. L'approche **SHAP** (*SHapley Additive exPlanations*) introduite par Lundberg et Lee [6], et son algorithme exact en temps polynomial pour les arbres **TreeSHAP** [7], permettent d'attribuer à chaque descripteur une contribution locale additive garantissant la cohérence avec la sortie du modèle. Parallèlement, les travaux de Platt [9], Zadrozny et Elkan [10] et Guo et al. [11] rappellent que les arbres de décision non étalonnés produisent des scores de confiance biaisés, justifiant l'utilisation de la **calibration isotonique ou sigmoïde hors-pli (OOF)** évaluée par le score de Brier et l'**ECE** (*Expected Calibration Error*).

---

## Chapitre 3 — Méthodologie CRISP-DM et Conception de l'Étude

### 3.1 Adaptation du cycle CRISP-DM au projet PhishGuard
Le projet suit rigoureusement les six phases itératives du standard **CRISP-DM** [2], adaptées aux exigences d'étanchéité anti-fuite et de sécurité défensive :

![Cycle CRISP-DM appliqué au projet PhishGuard](../docs/diagrams/diag_crisp_dm_phishguard.png)
*Figure 1 — Cycle CRISP-DM en six phases appliqué au projet PhishGuard (`PROJ-IASD01`), incluant les boucles itératives d'audit des biais et de calibration.*

| Phase CRISP-DM | Objectifs précis | Modules & Scripts associés | Résultats obtenus et vérifiés |
|---|---|---|---|
| **1. Business Understanding** | Détection passive 100 % hors-ligne, latence temps réel, explicabilité SOC, prise en compte du coût asymétrique FP/FN | `docs/`, `src/config.py` | Protocoles déployables `C` (URL seule) et `D` (hôte seul) isolés des variables DOM |
| **2. Data Understanding** | Audit qualité, valeurs manquantes, doublons, biais de collecte, 62 tests d'hypothèses + sensibilité par hôte | `src/data_loader.py`, `src/analytics.py` | `235 370` URLs uniques, `0` NaN, identification biais `https://www.` et pages vides |
| **3. Data Preparation** | Dédoublonnage strict, `raw_index`, normalisation unique `www.`, extraction déterministe `18 URL_ONLY` et `10 HOST_ONLY`, `log1p` | `src/build_features.py`, `src/url_features.py`, `src/host_features.py`, `src/preprocessing.py` | Matrices reproductibles `(235 370, 24)` et `(235 370, 16)`, `0 %` drift train/inférence |
| **4. Modeling** | Découpage `GroupShuffleSplit(Host)`, `GroupKFold(K=5)` + `GridSearchCV` (ML tabulaire uniquement), calibration OOF | `src/split.py`, `src/train.py`, `src/ml_benchmark.py` | Modèles champions gelés (`A..D`) + `HistGradientBoosting` (`PR-AUC=0,9982`, `5,6 ms`) + calibrateurs OOF |
| **5. Evaluation** | Métriques PR-AUC/ROC-AUC/F1/FPR/FNR/ECE, `leave-one-TLD-out`, G1/G2, ablation, sensibilité URL, PSL multi-splits, TreeSHAP | `src/evaluate.py`, `src/robustness.py`, `src/explain.py` | Audit complet des faiblesses (G2, slash final), `TreeSHAP` aligné `ColumnTransformer` |
| **6. Deployment** | Application Web Flask **PhishGuard**, API REST sécurisée CSP, sélection RF/HGB, lot CSV, `422+` tests CI | `webapp/webapp/`, `src/predict.py`, `.github/workflows/ci.yml` | Serveur fonctionnel vérifié par `pytest` et Playwright (`0` erreur inattendue) |

*Tableau 2 — Synthèse des six phases CRISP-DM, des modules logiciels correspondants et des résultats obtenus.*

### 3.2 Architecture globale du pipeline de données
Le flux de traitement interdit formellement toute information issue du jeu de test ou du jeu de validation d'influencer les transformateurs (`StandardScaler`, `RareTLDGrouper`, `OrdinalEncoder`), les grilles d'hyperparamètres, les seuils de décision ou les calibrateurs probabilistes. Toutes les transformations sont encapsulées dans des `Pipeline` scikit-learn et sauvegardées avec leurs métadonnées (`feature_cols`, `best_params`, version `scikit-learn`) afin de garantir l'isomorphisme exact entre entraînement et inférence.

---

## Chapitre 4 — Présentation Complète du Dataset PhiUSIIL

### 4.1 Source, provenance et caractéristiques générales
Le jeu de données utilisé est **PhiUSIIL Phishing URL Dataset** (identifiant UCI Machine Learning Repository `967`), publié par Prasad et Chandra [1]. Le fichier brut `PhiUSIIL_Phishing_URL_Dataset.csv` (`56,85 Mo`) contient **`235 795` lignes** et **`56` colonnes** :
- **Variable cible (`label`)** : binaire (`1` = site de phishing, `0` = site légitime ; renommée en interne `phishing` dans le pipeline pour lever toute ambiguïté sémantique).
- **Distribution brute / dédoublonnée** : après suppression des `425` doublons stricts sur la colonne `URL`, le corpus compte **`235 370` observations**, dont **`134 850` légitimes (`57,29 %`)** et **`100 520` phishing (`42,71 %`)**.
- **Cardinalité des hôtes** : **`219 094` hôtes distincts** (après normalisation `www.`). Les URLs légitimes ont un ratio exact de `1,00` URL par hôte, tandis que les URLs de phishing ont une moyenne de `1,19` URL par hôte (plusieurs chemins ou sous-domaines sur certains hébergements).

### 4.2 Taxonomie des 56 colonnes et disponibilité en production
Conformément à `src/config.py`, les `56` colonnes brutes se répartissent exactement en **quatre familles** (`18 + 26 + 6 + 6 = 56`) :
1. **`URL_ONLY` (`18` descripteurs)** : calculables uniquement depuis la chaîne d'URL brute (`URLLength`, `DomainLength`, `IsDomainIP`, `TLDLength`, `NoOfSubDomain`, `HasObfuscation`, `NoOfObfuscatedChar`, `ObfuscationRatio`, `NoOfLettersInURL`, `LetterRatioInURL`, `NoOfDegitsInURL`, `DegitRatioInURL`, `NoOfEqualsInURL`, `NoOfQMarkInURL`, `NoOfAmpersandInURL`, `NoOfOtherSpecialCharsInURL`, `SpacialCharRatioInURL`, `IsHTTPS`). **Disponibles hors-ligne (`< 1 ms`)**.
2. **`PAGE_FEATURES` (`26` descripteurs)** : propriétés extraites du code source HTML/DOM téléchargé (`LineOfCode`, `LargestLineLength`, `HasTitle`, `HasFavicon`, `Robots`, `IsResponsive`, `NoOfURLRedirect`, `NoOfSelfRedirect`, `HasDescription`, `NoOfPopup`, `NoOfiFrame`, `HasExternalFormSubmit`, `HasSocialNet`, `HasSubmitButton`, `HasHiddenFields`, `HasPasswordField`, `Bank`, `Pay`, `Crypto`, `HasCopyrightInfo`, `NoOfImage`, `NoOfCSS`, `NoOfJS`, `NoOfSelfRef`, `NoOfEmptyRef`, `NoOfExternalRef`). **Indisponibles sans requête HTTP**.
3. **`DERIVED_FEATURES` (`6` descripteurs)** : scores calculés ou agrégats dépendant de statistiques externes ou du titre HTML (`URLSimilarityIndex`, `CharContinuationRate`, `TLDLegitimateProb`, `URLCharProb`, `DomainTitleMatchScore`, `URLTitleMatchScore`). **Indisponibles / non reproductibles hors-ligne**.
4. **`METADATA & TARGET` (`6` colonnes)** : `FILENAME`, `URL`, `Domain`, `TLD`, `Title` et la cible `label` (`phishing`). Note : `Title` est une chaîne textuelle HTML inutilisée comme descripteur numérique, tandis que `TLD` (chaîne catégorielle) est utilisé uniquement dans les protocoles `A` et `B`.

### 4.3 Espace `HOST_ONLY` (`10` descripteurs supplémentaires — Expérience D)
Afin d'évaluer la détectabilité d'un site malveillant à partir du **seul nom d'hôte normalisé** (sans schéma `http`/`https`, sans `www.` initial, sans chemin ni paramètres — cas typique des journaux DNS passifs), `src/host_features.py` définit `10` descripteurs dédiés :

| # | Nom exact | Type | Signification et définition |
|---:|---|---|---|
| 1 | `HostLength` | `int` | Longueur totale en caractères du nom d'hôte normalisé |
| 2 | `HostTLDLength` | `int` | Longueur du TLD (dernier label après `.`, `0` si IP) |
| 3 | `HostNoOfSubDomain` | `int` | Nombre de sous-domaines (labels hors domaine+TLD) |
| 4 | `HostIsIP` | `int (0/1)` | Indique si l'hôte est une adresse IPv4 ou IPv6 |
| 5 | `HostNoOfDigits` | `int` | Nombre total de chiffres (`0-9`) dans l'hôte |
| 6 | `HostDigitRatio` | `float` | Proportion de chiffres `HostNoOfDigits / HostLength` |
| 7 | `HostNoOfLetters` | `int` | Nombre total de lettres (`a-z`) dans l'hôte |
| 8 | `HostLetterRatio` | `float` | Proportion de lettres `HostNoOfLetters / HostLength` |
| 9 | `HostNoOfHyphens` | `int` | Nombre de tirets (`-`) dans l'hôte (indicateur fréquent de typosquattage) |
| 10 | `HostLongestLabel` | `int` | Longueur maximale parmi les segments séparés par `.` |

*Tableau 3 — Dictionnaire des 10 descripteurs de l'espace `HOST_ONLY` (Expérience D). Le dictionnaire exhaustif des 56 colonnes brutes de PhiUSIIL figure en Annexe A.*

---

## Chapitre 5 — Qualité et Préparation des Données

### 5.1 Chargement, dédoublonnage et conservation de `raw_index`
Le module `src/data_loader.py` charge le fichier brut, contrôle le schéma attendu (`56` colonnes), convertit `label` en `phishing` (`int8`/`int64`), et **conserve explicitement l'index brut `raw_index`** avant toute opération de filtrage. Il supprime ensuite `425` doublons stricts sur la colonne `URL` (`keep='first'`), réduisant le jeu de `235 795` à **`235 370` observations**. La conservation de `raw_index` assure une traçabilité parfaite entre chaque ligne des matrices traitées (`url_features_all.csv` et `host_features_all.csv`) et le fichier UCI source.

### 5.2 Correctif critique de normalisation du préfixe `www.`
Lors de l'audit initial du code (`docs/AUDIT_INITIAL.md`), l'exécution des tests sur le CSV réel a révélé `10` échecs dus à une modification récente dans `src/host_features.py` : une boucle `while host.startswith("www."):` supprimait itérativement plusieurs préfixes `www.` consécutifs, fusionnant l'hôte `www.www.woodandthimble.com` avec `woodandthimble.com`. Cela faisait passer le nombre d'hôtes distincts de `219 094` à `219 093` et décalait le découpage `GroupShuffleSplit` de `188 492 / 46 878` vers `187 270 / 48 100`. Le rétablissement d'un test unique `if host.startswith("www."):` a restauré exactement `219 094` hôtes distincts et l'ensemble des tests de reproductibilité.

### 5.3 Analyse des valeurs aberrantes, asymétrie et colinéarité
L'audit quantitatif (`src/analytics.py`, `reports/tables/data_quality_outliers.csv`) sur les 50 variables numériques révèle une forte asymétrie positive (*right-skewed*) sur les variables de comptage, rendant la moyenne et l'écart-type peu représentatifs par rapport à la médiane et à l'IQR :

| Descripteur | Famille | Min | Q25 | Médiane | Q75 | Max | Borne sup. IQR | Outliers IQR | Skewness |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NoOfSubDomain` | `URL_ONLY` | 0 | 1 | 1 | 1 | 10 | 1,0 | `24,31 %` | `+1,81` |
| `NoOfDegitsInURL` | `URL_ONLY` | 0 | 0 | 0 | 0 | 2 011 | 0,0 | `21,75 %` | `+94,91` |
| `URLLength` | `URL_ONLY` | 13 | 23 | 27 | 34 | 6 097 | 50,5 | `9,50 %` | `+53,35` |
| `NoOfLettersInURL` | `URL_ONLY` | 0 | 10 | 14 | 20 | 5 191 | 35,0 | `8,30 %` | `+58,45` |
| `LineOfCode` | `PAGE_FEATURES` | 2 | 18 | 431 | 1 279 | 442 666 | 3 170,5 | `8,17 %` | `+53,04` |
| `NoOfEmptyRef` | `PAGE_FEATURES` | 0 | 0 | 0 | 1 | 4 887 | 2,5 | `16,51 %` | `+106,74` |
| `NoOfCSS` | `PAGE_FEATURES` | 0 | 0 | 2 | 8 | 35 820 | 20,0 | `7,61 %` | `+463,99` |
| `LargestLineLength` | `PAGE_FEATURES` | 22 | 200 | 1 091 | 8 047 | 13 975 732 | 19 817,5 | `7,41 %` | `+47,85` |

*Tableau 4 — Profil des principales valeurs aberrantes (règle de Tukey $Q_3 + 1{,}5 \times \text{IQR}$) et coefficients d'asymétrie.*

Par ailleurs, `reports/tables/feature_collinearity_pairs.csv` identifie **10 paires de variables fortement colinéaires** ($|\rho_{\text{Spearman}}| \ge 0{,}85$) : le triplet `HasObfuscation` / `NoOfObfuscatedChar` / `ObfuscationRatio` ($\rho = 1{,}0000$), `NoOfDegitsInURL` ↔ `DegitRatioInURL` ($\rho = 0{,}9968$), `URLLength` ↔ `NoOfLettersInURL` ($\rho = 0{,}9721$), `DomainTitleMatchScore` ↔ `URLTitleMatchScore` ($\rho = 0{,}9644$), `NoOfLettersInURL` ↔ `LetterRatioInURL` ($\rho = 0{,}9309$), `NoOfEqualsInURL` ↔ `NoOfQMarkInURL` ($\rho = 0{,}9098$), `NoOfCSS` ↔ `NoOfJS` ($\rho = 0{,}8838$) et `LineOfCode` ↔ `NoOfImage` ($\rho = 0{,}8667$).

### 5.4 Audit de cohérence Train / Inférence et préprocessing `ColumnTransformer`
La comparaison systématique entre les valeurs enregistrées dans le CSV PhiUSIIL et leur recalcul déterministe depuis l'URL brute (`reports/tables/feature_consistency_audit.csv`) met en lumière un fait essentiel :
- **`12` variables `URL_ONLY` (`RECALC`)** concordent à `98,66 %–99,99 %` avec le CSV original (`DomainLength` `99,98 %`, `IsDomainIP` `99,99 %`, `IsHTTPS` `99,79 %`, `NoOfQMarkInURL` `99,99 %`).
- **`6` variables `URL_ONLY` (`CSV_ONLY`)** divergent systématiquement des formules standards dans le CSV original (`URLLength` `20,58 %` de match exact avec `MAE = 0,794` suite à un artefact probable de troncature `s[:-1]` sur les URLs légitimes ; `NoOfLettersInURL` `0,0 %`, `MAE = 7,78` car PhiUSIIL compte ou exclut différemment le schéma/séparateurs ; `LetterRatioInURL` `0,0 %` ; `DegitRatioInURL` `79,3 %` ; `NoOfOtherSpecialCharsInURL` `0,01 %` ; `SpacialCharRatioInURL` `0,0 %`).
- **`32` variables (`PAGE_FEATURES` + `DERIVED_FEATURES`)** sont **indisponibles hors-ligne** et donc bannies des modèles déployables `C` et `D`.

En conséquence, `src/build_features.py` recalcule de manière **uniforme et déterministe** les 18 variables `URL_ONLY` (`url_features_all.csv`) et les 10 variables `HOST_ONLY` (`host_features_all.csv`) avec la même fonction Python que celle appelée en inférence (`src/url_features.py`, `src/host_features.py`), éliminant tout décalage train/serving.

Au sein du `Pipeline` scikit-learn (`src/preprocessing.py`), le `ColumnTransformer` applique :
1. Une transformation logarithmique **`log1p(clip(x, 0, None))`** sur les variables de comptage asymétriques (`skewness > 2`), suivie de `StandardScaler()` pour les modèles linéaires/SVM/KNN.
2. Un `passthrough` (ou `StandardScaler()` selon la famille d'algorithme) sur les indicateurs binaires et ratios bornés dans `[0, 1]`.
3. Pour les protocoles `A` et `B` uniquement, `RareTLDGrouper` regroupe les TLD rares en `"__other__"` avant `OrdinalEncoder(handle_unknown="use_encoded_value")` — ajusté **strictement à l'intérieur des plis d'entraînement**.

---

## Chapitre 6 — Analyse Exploratoire des Données (EDA)

Toutes les visualisations exploratoires de ce chapitre ont été générées (ou corrigées dans `src/analytics.py`) à partir des `235 370` observations réelles dédoublonnées.

### 6.1 Équilibre des classes et distributions des longueurs
La Figure 2 confirme un déséquilibre modéré (`57,29 %` légitimes vs `42,71 %` phishing), suffisant pour justifier l'évaluation par **PR-AUC** et **F1-Score** plutôt que par la seule exactitude globale (*Accuracy*).

![Distribution des classes dans PhiUSIIL](../reports/figures/phase4_class_distribution.png)
*Figure 2 — Répartition des `235 370` URLs dédoublonnées de PhiUSIIL par classe (`134 850` légitimes vs `100 520` phishing).*

La Figure 3 présente la comparaison réelle des longueurs d'URL (`URLLength`) et de domaine (`DomainLength`) tronquées au 99e centile pour la lisibilité : les URLs de phishing présentent une médiane de **`34` caractères** (`Q25 = 25`, `Q75 = 49`) contre **`26` caractères** (`Q25 = 22`, `Q75 = 30`) pour les sites légitimes. L'écart est plus resserré sur `DomainLength` (médiane `22` vs `19`), traduisant le fait que la longueur supplémentaire des URLs de phishing provient souvent de chemins, sous-domaines multiples ou chaînes de requête.

![Boxplot comparatif réel URLLength et DomainLength](../reports/figures/phase4_url_length_boxplot.png)
*Figure 3 — Boxplots comparatifs réels de `URLLength` et `DomainLength` par classe (PhiUSIIL dédoublonné, $N = 235\,370$, troncature visuelle $\le P_{99}$).*

### 6.2 Asymétrie et effet de la transformation `log1p`
La Figure 4 illustre l'impact de la transformation $x \mapsto \ln(1 + x)$ sur quatre variables de comptage majeures : l'asymétrie de `URLLength` chute de `53,35` à `2,30`, celle de `DomainLength` de `2,51` à `0,42`, celle de `LineOfCode` de `53,04` à `-0,48`, et celle de `NoOfImage` de `28,21` à `0,16`. Cette régularisation des queues lourdes est essentielle pour éviter l'instabilité numérique des classifieurs linéaires et à noyaux.

![Effet de la transformation log1p sur les distributions asymétriques](../reports/figures/eda_histograms_log1p.png)
*Figure 4 — Distributions brutes vs transformées par $\log(1+x)$ sur quatre descripteurs clés (`URLLength`, `DomainLength`, `LineOfCode`, `NoOfImage`).*

### 6.3 Extensions TLD et relations de corrélation (Pearson vs Spearman)
La Figure 5 montre la répartition des 5 principales extensions TLD (`com`, `org`, `net`, `app`, `uk`, totalisant `151 112` URLs). Certaines extensions (`.app`, `.net`) affichent des taux de phishing très contrastés, mais l'effet reste limité comparé aux signaux structurels.

![Top extensions TLD et taux de phishing](../reports/figures/phase4_top_tlds.png)
*Figure 5 — Fréquence et proportion de phishing des principales extensions de premier niveau (TLD) dans PhiUSIIL.*

Les Figures 6 et 7 comparent la corrélation linéaire de Pearson et la corrélation de rang de Spearman avec la variable cible, ainsi que la matrice de colinéarité entre les 25 attributs les plus corrélés. Les valeurs absolues de Spearman dépassent systématiquement celles de Pearson (par exemple `LineOfCode` ou `NoOfExternalRef` dont la relation avec le phishing est fortement monotone mais non linéaire), confirmant l'intérêt de modèles non paramétriques à base d'arbres.

![Corrélations Pearson vs Spearman avec la cible](../reports/figures/phase4_correlations_bar.png)
*Figure 6 — Comparaison des corrélations de Pearson et de Spearman avec la cible `phishing` (mise en évidence de la non-linéarité).*

![Matrice de corrélation de Spearman Top 25](../reports/figures/phase4_correlation_spearman_top25.png)
*Figure 7 — Heatmap des corrélations de rang de Spearman entre les 25 descripteurs les plus discriminants.*

### 6.4 Biais structurels majeurs du corpus PhiUSIIL
L'analyse exploratoire met en lumière trois biais de collecte déterminants pour l'interprétation des modèles :
1. **Biais du préfixe `https://www.`** (Figure 8) : **`100,0 %`** des `134 850` sites légitimes commencent par `https://www.`, contre seulement **`2,4 %`** des sites de phishing (`12,3 %` en `http://` sans `www`, `39,1 %` en `http://www.`, `46,2 %` en `https://` sans `www`).
2. **Biais des pages HTML vides ou minimales** (Figure 9) : **`61,8 %`** des pages phishing possèdent un code minimal (`LineOfCode <= 20`, contre `0,0 %` des légitimes), **`83,5 %`** ne contiennent aucune image (`NoOfImage == 0`, contre `1,0 %`), et **`95,6 %`** n'ont aucune balise méta description (`HasDescription == 0`, contre `26,3 %`). Ces chiffres traduisent la présence massive de pages de phishing déjà désactivées ou minimalistes lors de l'extraction.
3. **Biais des composants d'URL** (Figure 10) : la quasi-totalité des URLs légitimes de PhiUSIIL sont des racines nues sans chemin ni paramètres de requête.

![Biais du préfixe https://www. par classe](../reports/figures/phase4_prefix_bias.png)
*Figure 8 — Répartition des quatre préfixes d'URL (`http://`, `http://www.`, `https://`, `https://www.`) par classe dans PhiUSIIL.*

![Biais des descripteurs HTML par classe](../reports/figures/phase4_page_features_bias.png)
*Figure 9 — Taux de pages minimales (`LineOfCode <= 20`), sans image (`NoOfImage == 0`), sans description et avec `Robots == 1` par classe.*

![Analyse des composants structurels d'URL](../reports/figures/phase4_url_components_bias.png)
*Figure 10 — Comparaison de la présence de chemin, paramètres et fragments d'URL entre classes légitime et phishing.*

Enfin, dans l'espace `HOST_ONLY` (Expérience D, exempt du biais `https://www.`, Figure 11), `HostLetterRatio` ($|r|=0{,}453$), `HostNoOfSubDomain` ($|r|=0{,}431$) et `HostLength` ($|r|=0{,}386$) constituent les signaux lexicaux les plus discriminants du seul nom d'hôte.

![Analyse exploratoire de l'espace HOST_ONLY (Exp. D)](../reports/figures/eda_host_features_comparison.png)
*Figure 11 — Pouvoir discriminant univarié et distribution de `HostLength` dans l'espace `HOST_ONLY` (Expérience D).*

---

## Chapitre 7 — Analyse Statistique et Validation des Hypothèses

### 7.1 Fondements de l'inférence statistique et précautions sur grand $N$
Pour chaque variable testée, l'hypothèse nulle $H_0$ postule l'absence de différence ou d'indépendance statistique, tandis que l'hypothèse alternative $H_1$ affirme l'existence d'un écart ou d'une association. Le seuil de significativité global est fixé à $\alpha = 0{,}01$.

Deux précautions méthodologiques essentielles encadrent cette analyse sur $N = 235\,370$ observations :
1. **Significativité statistique vs importance pratique** : avec plus de $235\,000$ lignes, une différence minuscule produit mécaniquement une *p-value* extrêmement faible (parfois sous-débordée en flottant `float64` au-dessous de $10^{-308}$, notée ici `< 1e-15` ou `< 1e-300`, sans jamais être assimilée à une probabilité mathématiquement nulle). L'interprétation repose donc prioritairement sur les **tailles d'effet** ($V$ de Cramér, $|r|$ bisérial de rang, $\eta^2_H$, $\omega^2$).
2. **Correction des tests multiples ($m = 62$)** : pour prévenir l'inflation du risque de faux positifs (erreur de type I), chaque *p-value* est corrigée par **Bonferroni** ($p_{\text{Bonf}} = \min(1, m \cdot p)$, contrôle strict du FWER) et par **Benjamini-Hochberg** (contrôle du FDR).

### 7.2 Synthèse des familles de tests exécutées (`phase4_hypothesis_tests.csv`)

1. **Normalité (Shapiro-Wilk $n=5\,000$ + D'Agostino-Pearson $K^2$ sur $N=235\,370$)** :
   - Le test de Shapiro-Wilk [16], limité par `scipy` à $n \le 5\,000$ (échantillon stratifié), est complété par le test omnibus $K^2$ de D'Agostino-Pearson sur tout le corpus (`URLLength` : $W = 0{,}3606$, $K^2 = 759\,477{,}5$ ; `LineOfCode` : $W = 0{,}2075$, $K^2 = 757\,651{,}3$ ; `DomainLength` : $W = 0{,}7840$, $K^2 = 131\,209{,}8$ ; `URLSimilarityIndex` : $W = 0{,}7482$, $K^2 = 30\,076{,}6$).
   - $H_0$ de normalité est rejetée partout ($p_{\text{Bonf}} < 10^{-60}$), justifiant formellement l'emploi de tests **non-paramétriques** pour les comparaisons inter-classes.
2. **Homoscédasticité et comparaisons multi-groupes sur Top 5 TLDs ($N = 151\,112$)** :
   - Le test de **Levene** rejette l'égalité des variances entre les 5 TLDs majeurs (`.com`, `.org`, `.net`, `.app`, `.uk`) sur `URLLength` ($F = 100{,}36$, $p = 1{,}30 \times 10^{-86}$).
   - Le test non-paramétrique de **Kruskal-Wallis $H$** [15] ($H = 5\,898{,}63$, $p_{\text{FDR}} < 10^{-15}$) et une ANOVA de sensibilité ($F = 79{,}42$, $p = 1{,}76 \times 10^{-67}$) rejettent l'identité des distributions par TLD, mais avec une taille d'effet **faible** ($\eta^2_H = 0{,}0390$, $\omega^2 = 0{,}0021$).
3. **Mann-Whitney $U$ (`31` variables continues/comptage)** [14] :
   - Mesure la séparation stochastique entre classes légitime ($n_0 = 134\,850$) et phishing ($n_1 = 100\,520$) via la corrélation bisériale de rang $|r| = |1 - \frac{2U}{n_0 n_1}|$. Les effets les plus forts concernent `URLSimilarityIndex` ($|r|=0{,}974$), `LineOfCode` ($|r|=0{,}902$) et `NoOfImage` ($|r|=0{,}833$) ; parmi les variables purement URL, `NoOfDegitsInURL` ($|r|=0{,}455$), `LetterRatioInURL` ($|r|=0{,}429$) et `URLLength` ($|r|=0{,}338$) obtiennent un effet **moyen**.
4. **Test d'indépendance du $\chi^2$ (`19` variables binaires)** :
   - Tous les tableaux de contingence respectent la condition d'application ($E_{\min} \ge 206{,}3 \gg 5$). Comme l'illustre la Figure 12, `HasSocialNet` ($V = 0{,}7882$), `HasCopyrightInfo` ($V = 0{,}7433$), `HasDescription` ($V = 0{,}6900$) et `IsHTTPS` ($V = 0{,}6067$) présentent une association **forte**, tandis que `IsDomainIP` ($V = 0{,}0602$) reste d'effet **négligeable** malgré sa significativité ($p_{\text{FDR}} = 1{,}80 \times 10^{-187}$).

![Tailles d'effet des variables binaires (V de Cramér)](../reports/figures/phase4_chi2_contingency.png)
*Figure 12 — Classement des 10 variables binaires les plus associées à la classe `phishing` selon le $V$ de Cramér ($\chi^2$, $N = 235\,370$).*

### 7.3 Analyse de sensibilité sur l'indépendance intra-hôte (`219 094` hôtes uniques)
Étant donné que les URLs de phishing présentent un ratio moyen de `1,19` URL par hôte, plusieurs observations d'un même hôte pourraient violer partiellement l'hypothèse d'indépendance stricte des tests univariés. Une analyse de sensibilité dédiée (`src/analytics.py`, `statistical_host_sensitivity.csv`) a été exécutée en ne conservant qu'**une seule observation par `Host` unique** ($N_{\text{unique}} = 219\,094$) :

| Variable | Test statistique | Effet complet ($235\,370$) | Effet 1/Host ($219\,094$) | Écart absolu | $p_{\text{host}}$ |
|---|---|---:|---:|---:|---:|
| `URLSimilarityIndex` | Mann-Whitney $U$ (`r`) | `0,9922` | `0,9911` | `0,0010` | `< 1e-300` |
| `LineOfCode` | Mann-Whitney $U$ (`r`) | `0,9806` | `0,9838` | `0,0033` | `< 1e-300` |
| `NoOfImage` | Mann-Whitney $U$ (`r`) | `0,9593` | `0,9588` | `0,0005` | `< 1e-300` |
| `URLLength` | Mann-Whitney $U$ (`r`) | `0,4634` | `0,4009` | `0,0624` | `< 1e-300` |
| `NoOfDegitsInURL` | Mann-Whitney $U$ (`r`) | `0,4553` | `0,4028` | `0,0525` | `< 1e-300` |
| `DomainLength` | Mann-Whitney $U$ (`r`) | `0,2480` | `0,3034` | `0,0554` | `< 1e-300` |
| `IsHTTPS` | $\chi^2$ ($V$ de Cramér) | `0,6102` | `0,6565` | `0,0463` | `< 1e-300` |
| `HasSocialNet` | $\chi^2$ ($V$ de Cramér) | `0,7839` | `0,7685` | `0,0154` | `< 1e-300` |
| `HasCopyrightInfo` | $\chi^2$ ($V$ de Cramér) | `0,7432` | `0,7455` | `0,0023` | `< 1e-300` |
| `IsDomainIP` | $\chi^2$ ($V$ de Cramér) | `0,0602` | `0,0347` | `0,0256` | `3,54e-59` |

*Tableau 5 — Vérification de robustesse des tailles d'effet statistiques entre le corpus dédoublonné complet ($235\,370$) et un sous-ensemble strictement indépendant d'un seul enregistrement par hôte ($219\,094$).*

Toutes les conclusions statistiques et hiérarchies d'effets demeurent **pleinement invariantes** au niveau des hôtes indépendants (écart maximal de `0,0624` sur `URLLength` et `< 0,016` sur les variables dominantes).


---

## Chapitre 8 — Protocoles Expérimentaux et Stratégie de Découpage Sans Fuite

### 8.1 Hiérarchie des cinq protocoles expérimentaux (`A`, `B`, `B'`, `C`, `D`)
Afin de séparer scientifiquement l'apport réel des signaux syntaxiques d'une URL de la fuite d'information liée aux variables DOM post-téléchargement et aux artefacts de collecte, le projet structure l'apprentissage supervisé selon **cinq protocoles progressifs** (Tableau 6).

| Protocole | Périmètre de variables | Nb vars | Objectif scientifique | Déployable en production ? |
|---|---|---:|---|---|
| **A** (`Full Raw`) | Corpus complet (hors identifiants `URL`, `Domain`, `TLD`) | `50` | Reproduire le benchmark académique initial | Non (fuite post-chargement + artefacts) |
| **B** (`Sans URLSimilarityIndex`) | Corpus complet sans `URLSimilarityIndex` | `49` | Mesurer l'effet de l'indice composite | Non (artefacts DOM & `TLDLegitimateProb`) |
| **B'** (`Page sans composite`) | Variables DOM + URL sans indices composites | `46` | Isoler la performance avec page HTML chargée | Partiel (nécessite fetch HTTP actif) |
| **C** (`URL-Only Strict`) | **18 variables purement lexicales/URL** | `18` | Classification **hors-ligne avant navigation** | **Oui (Modèle Champion C)** |
| **D** (`Host-Only Strict`) | **10 variables purement liées à l'hôte** | `10` | Borne inférieure robuste aux préfixes `http/www` | **Oui (Audit sans préfixe)** |

*Tableau 6 — Définition scientifique et opérationnelle des cinq protocoles expérimentaux de PROJ-IASD01.*

### 8.2 Justification mathématique du découpage groupé par `Host` (`GroupShuffleSplit` & `GroupKFold`)
Dans un corpus contenant $235\,370$ observations réparties sur $219\,094$ hôtes distincts, $7\,434$ hôtes apparaissent plusieurs fois (principalement des sites de phishing partageant un sous-domaine ou une URL avec paramètres). Un découpage aléatoire stratifié classique (`train_test_split`) placerait des URLs du même hôte simultanément en apprentissage et en test, provoquant une **fuite de groupe (*group leakage*)** : le modèle mémorise alors la longueur ou la structure exacte d'un hôte plutôt que d'apprendre des motifs généralisables.

Nous imposons donc un partitionnement strictement disjoint par hôte normalisé (`Host`) :
- **Séparation Train / Test (`80% / 20%`)** via `GroupShuffleSplit(random_state=42)` : $188\,492$ observations en apprentissage ($175\,275$ hôtes distincts) et $46\,878$ en test ($43\,819$ hôtes distincts, soit $19\,826$ phishing et $27\,052$ légitimes). Intersection exacte des hôtes : $|\mathcal{H}_{\text{train}} \cap \mathcal{H}_{\text{test}}| = 0$.
- **Validation croisée ($K = 5$)** via `GroupKFold(n_splits=5)` à l'intérieur de l'ensemble d'entraînement uniquement : aucun hôte ne traverse deux plis de validation.

![Comparaison entre découpage par Host et découpage PSL](diagrams/diag_host_vs_psl_split.png)
*Figure 13 — Architecture comparative du découpage groupé par `Host` (`219 094` groupes) et de l'audit multi-graines par domaine enregistrable PSL (`174 872` groupes).*

### 8.3 Audit de fuite et généralisation multi-graines `Host` vs `RegistrableDomain_PSL`
Un audit supplémentaire via la *Public Suffix List* (`tldextract`, `domain_leakage_audit.csv`) a révélé que si `0` hôte est partagé entre Train et Test, **$4\,056$ domaines enregistrables PSL** (`eTLD+1`, comme des sous-domaines hébergés sur `blogspot.com`, `000webhostapp.com` ou `github.io`) apparaissent dans les deux ensembles, représentant $7\,301$ observations de test ($15{,}57\,\%$).

Afin de quantifier l'impact exact de ce recouvrement résiduel de sous-domaines sur la capacité de généralisation, nous avons exécuté une expérience de sensibilité **multi-graines sur 5 seeds (`42, 101, 202, 303, 404`)** dans `src/robustness.py` (`domain_generalization_splits.csv`) comparant directement `GroupShuffleSplit(Host)` et `GroupShuffleSplit(RegistrableDomain_PSL)` :

| Protocole | Critère de groupement | PR-AUC Moyen ($\pm$ écart-type) | ROC-AUC Moyen | F1 Moyen | Phishing Test (%) |
|---|---|---:|---:|---:|---:|
| **Exp. C (18 vars)** | `Host` (`219 094` groupes) | `0,99787` ($\pm 0,00018$) | `0,99732` | `0,99374` | `42,29% – 43,03%` |
| **Exp. C (18 vars)** | `PSL eTLD+1` (`174 872` groupes) | `0,99790` ($\pm 0,00011$) | `0,99736` | `0,99399` | `40,18% – 44,74%` |
| **Exp. D (10 vars)** | `Host` (`219 094` groupes) | `0,85895` ($\pm 0,00678$) | `0,84839` | `0,74098` | `42,29% – 43,03%` |
| **Exp. D (10 vars)** | `PSL eTLD+1` (`174 872` groupes) | `0,84725` ($\pm 0,01269$) | `0,83910` | `0,73041` | `39,77% – 44,24%` |

*Tableau 7 — Sensibilité de la généralisation sur 5 graines aléatoires selon le niveau de groupement (`Host` vs `RegistrableDomain_PSL`).*

Deux enseignements majeurs ressortent du Tableau 7 :
1. Sur l'**Expérience C**, la différence entre `Host` (`0,99787`) et `PSL` (`0,99790`) est quasi nulle (`< 0,0001`), car les 18 variables lexicales s'appuient principalement sur des propriétés structurelles globales de l'URL plutôt que sur des signatures propres à un fournisseur d'hébergement partagé.
2. Sur l'**Expérience D** (hôte seul), le passage au groupement `PSL` abaisse le PR-AUC moyen de **`-0,0117`** (`0,8590 -> 0,8473`) et presque double l'écart-type (`0,0068 -> 0,0127`), démontrant qu'environ $1{,}2$ point de PR-AUC du modèle D provenait de sous-domaines issus de plateformes d'hébergement gratuites partagées entre Train et Test.

---

## Chapitre 9 — Familles d'Algorithmes et Justification Scientifique (Sans Deep Learning)

### 9.1 Conformité aux exigences du cours et choix des 8 familles évaluées
Conformément aux consignes strictes du module de Data Mining, **aucun réseau de neurones profonds (Deep Learning) ni Grand Modèle de Langage (LLM)** n'est utilisé comme classifieur. Le benchmark s'appuie exclusivement sur des algorithmes d'apprentissage supervisé tabulaire classiques et d'ensembles d'arbres, adaptés aux distributions asymétriques et aux interactions non-linéaires mises en évidence lors de l'analyse statistique :

1. **Modèles linéaires régularisés** : `LogisticRegression` ($L_2$, `StandardScaler`) et `LinearSVC` (`max_iter=5000`, `StandardScaler`) servent de références paramétriques linéairement séparables.
2. **Séparateur à noyau non-linéaire** : `SVC(kernel="rbf")` capture des frontières courbes dans l'espace normalisé.
3. **Apprentissage paresseux par voisinage** : `KNeighborsClassifier` (distance euclidienne sur variables standardisées) mesure l'effet de proximité locale.
4. **Arbre de décision simple** : `DecisionTreeClassifier` fournit une règle interprétable par partitionnement orthogonal.
5. **Forêts aléatoires (*Bagging*)** : `RandomForestClassifier` réduit la variance par agrégation de $200$ arbres décorrélés (`max_depth=20`), insensible aux échelles et compatible avec `TreeExplainer` exact.
6. **Forêts extrêmement aléatoires** : `ExtraTreesClassifier` introduit des seuils de coupure aléatoires supplémentaires pour tester la robustesse de la variance.
7. **Gradient Boosting par histogrammes** : `HistGradientBoostingClassifier` construit séquentiellement des arbres additifs minimisant la perte logistique binaire (*log-loss*) par discrétisation en $255$ bins, offrant une précision maximale et une latence d'inférence ultra-faible (`~5,6 ms` contre `~106 ms` pour RandomForest).
8. **Baseline naïve** : `DummyClassifier(strategy="most_frequent")` et l'heuristique déterministe `PrefixRule` ($0$ paramètre appris) servent de garde-fous contre l'illusion de performance.

![Positionnement comparatif des familles d'algorithmes](diagrams/diag_ml_algorithms.png)
*Figure 14 — Positionnement des familles d'algorithmes classiques et ensemblistes retenues dans PhishGuard (biais, variance, latence et explicabilité).*

### 9.2 Fondements mathématiques des deux modèles principaux retenus
#### RandomForestClassifier (Modèle de référence gelé)
Pour un ensemble de $M = 200$ arbres de décision $T_m$ entraînés sur des échantillons bootstrap et des sous-ensembles aléatoires de $\lfloor \sqrt{p} \rfloor$ attributs à chaque nœud, la probabilité prédite de phishing est :
$$\hat{p}_{\text{RF}}(x) = \frac{1}{M} \sum_{m=1}^{M} \hat{p}_{T_m}(y = 1 \mid x)$$
Le critère de pureté de Gini utilisé à chaque division minimisant l'impureté pondérée s'écrit $G(t) = 1 - \sum_{k \in \{0,1\}} p(k \mid t)^2$.

#### HistGradientBoostingClassifier (Modèle avancé intégré)
Le boosting par gradient optimise de manière additive une fonction de score brut en *log-odds* $F_M(x) = F_0 + \sum_{m=1}^{M} \nu \, h_m(x)$ minimisant la perte logistique binaire $\mathcal{L}(y, F) = -[y \log \sigma(F) + (1-y)\log(1 - \sigma(F))]$ :
$$h_m = \arg\min_{h} \sum_{i=1}^{n} \left( g_i - h(x_i) \right)^2 \quad \text{où } g_i = -\frac{\partial \mathcal{L}(y_i, F_{m-1}(x_i))}{\partial F_{m-1}(x_i)}$$
La probabilité prédite est obtenue par la fonction sigmoïde $\hat{p}_{\text{HGB}}(x) = \sigma(F_M(x)) = \frac{1}{1 + e^{-F_M(x)}}$, ce qui explique pourquoi `TreeExplainer` opère naturellement dans l'espace des *log-odds* pour ce modèle.

---

## Chapitre 10 — Entraînement, Optimisation par GridSearchCV et Benchmark Complet

### 10.1 Grilles d'hyperparamètres et protocole de sélection par `GroupKFold` ($K=5$)
Conformément aux exigences académiques, la sélection des hyperparamètres est réalisée exclusivement sur l'ensemble d'entraînement ($N = 188\,492$) via `GridSearchCV` avec **validation croisée groupée `GroupKFold(n_splits=5)`** et optimisation selon l'**Average Precision (PR-AUC)**, métrique privilégiée en cybersécurité car plus sensible aux faux positifs sur classes déséquilibrées que la ROC-AUC :
- **RandomForest** : `n_estimators` $\in \{100, 200\}$, `max_depth` $\in \{10, 20, \text{None}\}$, `min_samples_leaf` $\in \{1, 5\}$. Hyperparamètres optimaux retenus pour C et D : `n_estimators=200, max_depth=20`.
- **HistGradientBoosting** : `learning_rate` $\in \{0,05, 0,1\}$, `max_depth` $\in \{6, 12\}$, `max_iter` $\in \{150, 300\}$. Retenu pour Exp. C : `learning_rate=0.1, max_depth=12, max_iter=150` (`cv_ap_mean = 0,998378`) ; pour Exp. D : `learning_rate=0.1, max_depth=12, max_iter=300` (`cv_ap_mean = 0,855643`).
- **ExtraTrees** : `n_estimators` $\in \{100, 200\}$, `max_depth` $\in \{10, 20\}$. Retenu pour Exp. C : `n_estimators=200, max_depth=20` ; pour Exp. D : `n_estimators=100, max_depth=20`.

### 10.2 Résultats comparatifs sur les protocoles A, B, B', C et D
Le Tableau 8 synthétise les performances observées sur le jeu de test strictement disjoint ($N = 46\,878$) pour l'ensemble des protocoles.

| Protocole | Modèle | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** (`50 vars`) | `RandomForest` | `1,0000` | `1,0000` | `1,0000` | `1,0000` | `1,0000` | `1,0000` | `0` | `0` |
| **B** (`49 vars`) | `LogisticRegression` | `0,99996` | `0,99995` | `0,99995` | `0,99995` | `1,0000` | `1,0000` | `1` | `1` |
| **B'** (`46 vars`) | `RandomForest` | `0,99951` | `0,99934` | `0,99950` | `0,99942` | `1,0000` | `1,0000` | `13` | `10` |
| **C** (`18 vars`) | **`HistGradientBoosting`** | **`0,99505`** | **`0,99766`** | **`0,99062`** | **`0,99413`** | **`0,99783`** | **`0,99824`** | **`46`** | **`186`** |
| **C** (`18 vars`) | `RandomForest` | `0,99465` | `0,99685` | `0,99047` | `0,99365` | `0,99739` | `0,99792` | `62` | `189` |
| **C** (`18 vars`) | `DecisionTree` | `0,99482` | `0,99766` | `0,99006` | `0,99385` | `0,99528` | `0,99564` | `46` | `197` |
| **C** (`18 vars`) | `ExtraTrees` | `0,97956` | `0,99408` | `0,95738` | `0,97539` | `0,99728` | `0,99750` | `113` | `845` |
| **C** (`18 vars`) | `LinearSVC` | `0,98959` | `0,99096` | `0,98436` | `0,98765` | `0,99694` | `0,99725` | `178` | `310` |
| **C** (`18 vars`) | `KNN` | `0,98605` | `0,98655` | `0,98038` | `0,98346` | `0,99568` | `0,99409` | `265` | `389` |
| **C** (`18 vars`) | `LogisticRegression` | `0,98099` | `0,98829` | `0,96651` | `0,97728` | `0,99690` | `0,99715` | `227` | `664` |
| **D** (`10 vars`) | **`HistGradientBoosting`** | **`0,81119`** | `0,88404` | **`0,63714`** | **`0,74055`** | **`0,84740`** | **`0,85957`** | `1657` | **`7194`** |
| **D** (`10 vars`) | `RandomForest` | `0,81119` | `0,88447` | `0,63674` | `0,74043` | `0,84734` | `0,85852` | `1649` | `7202` |
| **D** (`10 vars`) | `ExtraTrees` | `0,81130` | `0,88821` | `0,63356` | `0,73958` | `0,84617` | `0,85877` | `1581` | `7265` |
| **Baseline** | `PrefixRule` (heuristique) | `0,99000` | `1,00000` | `0,97634` | `0,98803` | `0,98817` | `0,98635` | `0` | `469` |
| **Baseline** | `DummyClassifier` | `0,57707` | `0,00000` | `0,00000` | `0,00000` | `0,50000` | `0,42293` | `0` | `19826` |

*Tableau 8 — Benchmark complet sur le jeu de test disjoint (`N = 46 878`, `19 826` phishing, `27 052` légitimes).*

### 10.3 Compromis précision / latence / empreinte mémoire
Au-delà des métriques prédictives pures, le benchmark étendu (`ml_benchmark_extended_C_D.csv`) met en lumière un avantage opérationnel décisif de `HistGradientBoostingClassifier` :
- **Latence unitaire** : **`5,625 ms`** en Exp. C (contre `106,362 ms` pour `RandomForest`, soit un gain de vitesse d'un facteur **`18,9×`**) et `12,962 ms` pour un lot de `1 000` URLs (contre `205,092 ms`).
- **Empreinte disque** : **`0,21 Mo`** en Exp. C (`0,29 Mo` en Exp. D) contre **`30,79 Mo`** (`52,44 Mo` en Exp. D) pour `RandomForest`, soit un allègement mémoire supérieur à **`145×`**.
- **Réduction des faux positifs** : sur l'Expérience C, `HistGradientBoosting` réduit les faux positifs de `62` à **`46`** (`-25,8%`) tout en améliorant le rappel (`186` FN contre `189`).

![Courbes ROC et Precision-Recall comparées C et D](../reports/figures/roc_pr_comparison_C_D.png)
*Figure 15 — Comparaison des courbes ROC et Precision-Recall entre l'Expérience C (URL-Only) et l'Expérience D (Host-Only).*

![Courbes d'apprentissage de RandomForest sur l'Expérience C](../reports/figures/learning_curve_C_RandomForest.png)
*Figure 16 — Courbe d'apprentissage (`GroupKFold`, $K=5$) de l'Expérience C montrant la convergence sans surapprentissage majeur à mesure que la taille du jeu d'entraînement croît.*

---

## Chapitre 11 — Calibration Probabiliste et Politiques de Seuillage Décisionnel

### 11.1 Pourquoi un score élevé ne garantit pas une probabilité calibrée
En cybersécurité opérationnelle, un centre d'opérations (SOC) n'exploite pas uniquement une étiquette binaire $\{0, 1\}$, mais une **probabilité estimée fiable** permettant de trier les alertes par niveau de risque et d'ajuster dynamiquement le seuil de blocage. Un modèle ensembliste peut obtenir une excellente discrimination (PR-AUC $\approx 0,998$) tout en produisant des probabilités mal calibrées (sur-confiance ou sous-confiance).

La qualité de calibration est mesurée par deux métriques complémentaires :
- **Score de Brier** : $\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2$ (plus il est proche de `0`, meilleure est la précision probabiliste).
- **Expected Calibration Error (ECE)** sur $B = 10$ intervalles uniformes :
$$\text{ECE} = \sum_{b=1}^{B} \frac{|I_b|}{N} \left| \text{acc}(I_b) - \text{conf}(I_b) \right|$$

### 11.2 Calibration OOF (*Out-of-Fold*) : Platt Scaling vs Régression Isotonique
Afin d'éviter toute fuite du jeu de test lors de l'ajustement du calibrateur, deux méthodes non-paramétrique et paramétrique sont ajustées exclusivement sur les prédictions hors-pli (*Out-of-Fold*, `GroupKFold K=5`) du jeu d'entraînement :
1. **Platt Scaling (Sigmoïde)** : ajuste une régression logistique $P(y=1 \mid s) = \sigma(a s + b)$ sur les scores bruts.
2. **Régression Isotonique** : ajuste une fonction monotone non-décroissante par morceaux minimisant l'erreur quadratique moyenne.

### 11.3 Validation sur pli indépendant et comparaison RF vs HistGB
Conformément aux bonnes pratiques d'audit probabiliste, nous avons vérifié (`src/ml_benchmark.py`, `calibration_independent_check.csv`) que la calibration OOF se généralise à la fois sur un pli de validation OOF indépendant (`indep_oof_val`) et sur le jeu de test (`test`), pour `RandomForest` comme pour `HistGradientBoosting` (Tableau 9).

| Exp. | Modèle | Méthode | Brier (OOF Indep) | ECE (OOF Indep) | Brier (Test) | ECE (Test) |
|---|---|---|---:|---:|---:|---:|
| **C** | `RandomForest` | Brut (non calibré) | `0,004845` | `0,004133` | `0,005011` | `0,003886` |
| **C** | `RandomForest` | Platt (Sigmoïde) | `0,004725` | `0,002156` | `0,004892` | `0,001892` |
| **C** | `RandomForest` | **Isotonique (OOF)** | **`0,004515`** | **`0,000424`** | **`0,004732`** | **`0,000594`** |
| **C** | `HistGradientBoosting` | Brut (non calibré) | `0,004150` | `0,002028` | `0,004341` | `0,002154` |
| **C** | `HistGradientBoosting` | **Isotonique (OOF)** | **`0,004055`** | **`0,000516`** | **`0,004239`** | **`0,000538`** |
| **D** | `RandomForest` | Brut (non calibré) | `0,143039` | `0,019565` | `0,136525` | `0,014860` |
| **D** | `RandomForest` | Platt (Sigmoïde) | `0,143342` | `0,013085` | `0,137538` | `0,031867` |
| **D** | `RandomForest` | **Isotonique (OOF)** | **`0,142226`** | **`0,012984`** | **`0,136165`** | **`0,011910`** |
| **D** | `HistGradientBoosting` | Brut (non calibré) | `0,143257` | `0,015346` | `0,136347` | `0,012053` |
| **D** | `HistGradientBoosting` | Isotonique (OOF) | `0,142361` | `0,012912` | `0,136464` | `0,015202` |

*Tableau 9 — Évaluation comparative de la calibration OOF (Platt vs Isotonique) sur pli indépendant et jeu de test.*

Sur l'Expérience C, la calibration isotonique réduit l'ECE d'un facteur **`6,5×`** pour `RandomForest` (`0,003886 -> 0,000594`) et d'un facteur **`4×`** pour `HistGradientBoosting` (`0,002154 -> 0,000538`). À l'inverse, sur l'Expérience D, la calibration sigmoïde de Platt dégrade l'ECE sur test (`0,031867`), démontrant que la relation score-probabilité sur l'hôte seul n'est pas sigmoïdale et justifiant la sélection de la régression isotonique.

![Courbes de calibration C et D](../reports/figures/calibration_curves_C_D.png)
*Figure 17 — Diagrammes de fiabilité (*reliability diagrams*) comparant les probabilités brutes, Platt et Isotoniques pour les protocoles C et D.*

### 11.4 Politiques de seuillage OOF (`Standard`, `Optimal F1`, `High Precision`)
Les seuils décisionnels sont optimisés sur les scores OOF (`threshold_oof_analysis_C_D.csv`) sans consulter le jeu de test :
- **Expérience C (`RandomForest`)** : le seuil standard `0,50` obtient déjà `Precision = 0,99685` (`62` FP) et `F1 = 0,99365` ; le seuil `Optimal_F1_OOF = 0,56` porte le `F1` à `0,99385` en réduisant les faux positifs à `52` (`-10` FP pour seulement `+2` FN).
- **Expérience D (`RandomForest`)** : au seuil standard `0,50`, le modèle génère `1 649` faux positifs (`Precision = 0,8845`, `Recall = 0,6367`). Deux politiques adaptées aux cas d'usage sont exposées dans l'API et l'interface Web :
  - `Optimal_F1_OOF (0,26)` : augmente le rappel à `0,7535` (`F1 = 0,7452`) mais élève les faux positifs à `5 327` (`FPR = 19,69%`).
  - **`High_Precision_OOF (0,9356)`** : contraint la précision à **`0,9904`** (`FP = 91`, `FPR = 0,336%`) au prix d'un rappel de `0,4739`, rendant l'Expérience D utilisable comme filtre de blocage automatique à très faible taux de fausse alarme.

---

## Chapitre 12 — Audit Approfondi des Biais, Erreurs, Ablation et Robustesse

### 12.1 Décomposition des Faux Positifs et Faux Négatifs (`error_breakdown_C_D.csv`)
L'inspection systématique des erreurs du modèle `RandomForest` sur le jeu de test ($46\,878$ URLs) met en évidence une asymétrie structurelle liée au préfixe URL :
- **Expérience C** : les **`62` Faux Positifs** (sites légitimes classés phishing) sont à **`100,00%`** (`62 / 62`) dotés d'un préfixe `https://www.` ou `www.` (score moyen `0,7141`, dominés par `.com (26)`, `.org (7)`, `.uk (5)`). Les **`189` Faux Négatifs** (phishings manqués) comptent `45,50%` (`86 / 189`) d'URLs `https://www.` (score moyen `0,0932`, `.com (82)`, `.co (32)`, `.app (7)`). Aucune erreur de test ne possède de chemin non-vide (`has_nonempty_path_count = 0`), confirmant l'absence de chemins profonds dans le jeu de test.
- **Expérience D** : les `1 649` FP sont également à `100%` en `https://www.`, tandis que `68,72%` (`4 949 / 7 202`) des FN appartiennent à ce sous-groupe.

### 12.2 Audit ciblé du sous-groupe critique $G_2$ (`27 252` URLs `https://www.`)
Le sous-groupe **$G_2$** regroupe toutes les URLs du jeu de test débutant par `https://www.` ($27\,252$ observations), où la quasi-totalité des observations sont légitimes (`27 052`) et seulement **`200` sont des sites de phishing** ($0{,}734\,\%$). Dans ce régime réaliste où le raccourci `https://www.` est neutralisé, `PrefixRule` s'effondre complètement (`F1 = 0,0`, `PR-AUC = 0,0073`). L'audit (`subgroup_g2_detailed.csv`) révèle les performances réelles des classifieurs sur $G_2$ (Tableau 10).

| Modèle sur $G_2$ (`27 252` URLs) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`HistGradientBoosting` (Exp. C)** | **`0,99505`** | **`0,70701`** | `0,55500` | **`0,62185`** | **`0,86066`** | **`0,58517`** | `111` | **`46`** | `89` |
| `RandomForest` (Exp. C) | `0,99461` | `0,64740` | **`0,56000`** | `0,60054` | `0,84264` | `0,55207` | `112` | `61` | `88` |
| `DecisionTree` (Exp. C) | `0,99483` | `0,69333` | `0,52000` | `0,59429` | `0,83768` | `0,49643` | `104` | `46` | `96` |
| `LogisticRegression` (Exp. C) | `0,99218` | `0,44382` | `0,39500` | `0,41799` | `0,83559` | `0,34716` | `79` | `99` | `121` |
| `PrefixRule` (Heuristique) | `0,99266` | `0,00000` | `0,00000` | `0,00000` | `0,50000` | `0,00734` | `0` | `0` | `200` |

*Tableau 10 — Performances comparatives dans le sous-groupe critique $G_2$ (`200` phishing contre `27 052` légitimes, tous en `https://www.`).*

L'analyse SHAP spécifique à $G_2$ (`subgroup_g2_shap_comparison.csv`) montre que, lorsque `IsHTTPS` est constant, le modèle s'appuie sur `URLLength` (`mean |SHAP| = 0,1254`), `LetterRatioInURL` (`0,0852`), `DomainLength` (`0,0617`) et `NoOfLettersInURL` (`0,0580`). `HistGradientBoosting` y surpasse nettement `RandomForest` (`+0,033` de PR-AUC et `-15` faux positifs).

### 12.3 Étude d'ablation des caractéristiques (`src/robustness.py`)
Afin de mesurer exactement la part de performance attribuable aux variables corrélées aux raccourcis de collecte, nous avons ré-entraîné des modèles sous 5 configurations d'ablation (`feature_ablation_results.csv`, Tableau 11).

| Configuration d'ablation | Nb vars | Global PR-AUC | Global F1 | $G_1$ PR-AUC | $G_2$ PR-AUC | $G_2$ F1 |
|---|---:|---:|---:|---:|---:|---:|
| **`C_full_18` (`HistGradientBoosting`)** | `18` | **`0,99824`** | **`0,99413`** | **`0,84974`** | **`0,58517`** | **`0,62185`** |
| `C_full_18` (`RandomForest`) | `18` | `0,99792` | `0,99368` | `0,84265` | `0,55220` | `0,60800` |
| `C_no_IsHTTPS_17` (`RandomForest`) | `17` | `0,99569` | `0,98544` | `0,83503` | `0,46905` | `0,52174` |
| `C_no_prefix_len_14` (sans `IsHTTPS`, `URLLength`, `NoOfLetters`, `LetterRatio`) | `14` | `0,87449` | `0,77680` | `0,68369` | `0,24028` | `0,14225` |
| `C_lexical_ratios_10` (ratios & caractères spéciaux uniquement) | `10` | `0,81553` | `0,74365` | `0,60351` | `0,19284` | `0,10954` |
| `D_host_only_10` (`RandomForest`) | `10` | `0,85852` | `0,74043` | — | `0,22537` | `0,09480` |

*Tableau 11 — Étude d'ablation progressive des groupes de variables sur les performances globales et les sous-groupes $G_1$ et $G_2$.*

Retirer uniquement `IsHTTPS` ne réduit le PR-AUC global que de `0,0022` car `URLLength`, `NoOfLettersInURL` et `LetterRatioInURL` encodent implicitement la présence des `12` caractères de `https://www.` (`C_no_prefix_len_14` chute à **`0,8745`** global et **`0,2403`** sur $G_2$). Cette ablation prouve quantitativement que la séparation à `0,998` repose massivement sur la combinaison `{IsHTTPS + longueur du préfixe}` présente dans PhiUSIIL.

### 12.4 Tests de sensibilité syntaxique sur URLs perturbées (`n = 1 000`)
Pour vérifier l'impact de perturbations syntaxiques inoffensives sur un échantillon stratifié de $1\,000$ URLs du jeu de test (`url_sensitivity_results.csv`), quatre transformations déterministes ont été appliquées en recalculant exactement les 18 attributs via `src/url_features.py` (Tableau 12) :

| Perturbation syntaxique | Effectif applicable ($N$) | Flip Rate (`RF`) | Flip Rate (`HistGB`) | Sens dominant des basculements |
|---|---:|---:|---:|---|
| `uppercase_host` (casse du domaine) | `1 000` | **`0,000%`** | **`0,000%`** | Totalement invariant (normalisation RFC) |
| `toggle_root_slash` (ajout/retrait `/` final) | `862` | **`63,341%`** | **`63,109%`** | `97,0%` (RF) / `96,6%` (HGB) Légitime $\to$ Phishing |
| `strip_www_prefix` (suppression `www.`) | `726` | **`61,157%`** | **`60,882%`** | `88,1%` (RF) Légitime $\to$ Phishing |
| `force_https_scheme` (`http://` $\to$ `https://`) | `263` | **`64,259%`** | **`64,259%`** | `100%` Phishing $\to$ Légitime |

*Tableau 12 — Tests de sensibilité syntaxique sous perturbations déterministes sur $1\,000$ URLs stratifiées.*

![Synthèse de l'ablation, sensibilité URL et généralisation G2](../reports/figures/bias_robustness_comparison.png)
*Figure 18 — Synthèse visuelle des expériences d'ablation (haut-gauche), sensibilité aux perturbations URL (haut-droite), comparaison sur $G_2$ (bas-gauche) et multi-graines `Host` vs `PSL` (bas-droite).*

Ces résultats constituent une preuve empirique irréfutable : l'ajout d'un simple slash terminal `/` (qui modifie `URLLength` de `+1` et `SpacialCharRatioInURL`) ou le retrait de `www.` inverse le verdict sur plus de **`61%` à `63%`** des URLs légitimes. Ce comportement ne traduit pas une faiblesse de `RandomForest` ou de `HistGradientBoosting`, mais la fidélité fidèle des modèles aux artefacts de collecte du jeu de données PhiUSIIL — justifiant l'avertissement explicite intégré dans l'interface Web et la documentation.

---

## Chapitre 13 — Explicabilité XAI via TreeSHAP et Cohérence des Attributions

### 13.1 Principe mathématique de TreeSHAP et propriété d'additivité
Pour garantir la transparence des décisions auprès des analystes SOC, PhishGuard intègre **TreeSHAP** [17], qui calcule en temps polynomial la valeur de Shapley exacte $\phi_i(x)$ de chaque attribut $i \in \{1, \dots, p\}$ en exploitant la structure arborescente :
$$\phi_i(x) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(|F| - |S| - 1)!}{|F|!} \left[ f_{S \cup \{i\}}(x_{S \cup \{i\}}) - f_S(x_S) \right]$$

Deux espaces de sortie distincts sont gérés rigoureusement dans `src/explain.py` selon l'algorithme choisi :
1. **Espace des probabilités (`RandomForestClassifier`)** : `TreeExplainer(rf_model)` vérifie l'additivité exacte :
   $$f(x) = \phi_0 + \sum_{i=1}^{p} \phi_i(x) = \hat{p}_{\text{RF}}(y = 1 \mid x)$$
2. **Espace des *log-odds* (`HistGradientBoostingClassifier`)** : `TreeExplainer(hgb_model)` produit des contributions additives sur la marge logistique :
   $$F(x) = \phi_0 + \sum_{i=1}^{p} \phi_i(x) \quad \text{et} \quad \sigma(F(x)) = \frac{1}{1 + e^{-(\phi_0 + \sum_{i=1}^{p} \phi_i(x))}} = \hat{p}_{\text{HGB}}(y = 1 \mid x)$$

Les tests unitaires automatisés (`tests/test_explain.py`) vérifient systématiquement que l'écart de reconstruction $|\text{reconstructed} - \hat{p}|$ est inférieur à $10^{-6}$ (en pratique `< 10^{-15}` sur les captures en direct).

### 13.2 Importance globale TreeSHAP vs Importance par Permutation (`Exp. C` et `Exp. D`)
Le Tableau 13 confronte l'importance globale moyenne $|\phi_i|$ (`shap_global_importance_C.csv`, $n = 500$ échantillons stratifiés) avec l'importance par permutation sur le PR-AUC (`permutation_importance_C.csv`).

| Rang | Attribut (Exp. C) | `mean(abs(φᵢ))` SHAP | `mean(φᵢ)` signé | Importance Permutation (PR-AUC) |
|---:|---|---:|---:|---:|
| 1 | `IsHTTPS` | **`0,2471`** | `-0,0404` | **`0,1814`** ($\pm 0,0017$) |
| 2 | `URLLength` | **`0,1057`** | `-0,0011` | **`0,1361`** ($\pm 0,0014$) |
| 3 | `LetterRatioInURL` | `0,0575` | `-0,0019` | `0,0192` ($\pm 0,0003$) |
| 4 | `NoOfLettersInURL` | `0,0524` | `-0,0129` | `0,0176` ($\pm 0,0002$) |
| 5 | `NoOfDegitsInURL` | `0,0504` | `-0,0030` | `0,00036` |
| 6 | `DomainLength` | `0,0441` | `+0,0102` | `0,0234` ($\pm 0,0004$) |
| 7 | `DegitRatioInURL` | `0,0389` | `+0,0012` | `0,00009` |
| 8 | `NoOfSubDomain` | `0,0306` | `+0,0052` | **`0,0359`** ($\pm 0,0013$) |

*Tableau 13 — Convergence des classements d'importance globale entre TreeSHAP et Permutation Importance sur l'Expérience C.*

Sur l'**Expérience D** (`shap_global_importance_D.csv`), la hiérarchie repose sur `HostNoOfSubDomain` (`0,0967`), `HostLength` (`0,0521`), `HostLetterRatio` (`0,0465`), `HostNoOfDigits` (`0,0412`) et `HostDigitRatio` (`0,0408`).

![Importance globale SHAP sur les expériences C et D](../reports/figures/shap_global_importance_C_D.png)
*Figure 19 — Importance globale moyenne ($|\phi_i|$) des attributs par TreeSHAP pour l'Expérience C (`18` variables) et l'Expérience D (`10` variables).*

### 13.3 Correction critique d'alignement des variables SHAP (`15 / 18`)
Lors de l'audit approfondi du module `src/explain.py`, une anomalie majeure a été identifiée et corrigée : dans l'ancienne version, la liste des descriptions et l'ordre de lecture des attributs ne suivaient pas l'ordre canonique exact `feature_names_in_` du modèle entraîné, provoquant une **permutation de 15 caractéristiques sur 18** dans l'affichage des contributions locales. La correction impose désormais un alignement strict sur l'ordre exact des colonnes d'entraînement du modèle sérialisé, vérifié par un test unitaire dédié d'invariance d'indexation.

### 13.4 Visualisation locale : Graphique Waterfall interactif
Pour chaque URL soumise, l'interface génère un **graphique Waterfall SVG/Canvas dynamique** partant de la valeur de base $\phi_0$, cumulant les contributions positives (en rouge, augmentant le risque de phishing) et négatives (en bleu/vert, orientant vers la légitimité) jusqu'au score final, avec affichage explicite de l'espace (`probabilité` ou `log-odds`) et vérification mathématique de la somme.

---

## Chapitre 14 — Conception Logicielle, Architecture et Modélisation UML

### 14.1 Architecture modulaire découplée (`src/` vs `webapp/` vs `models/` vs `reports/`)
L'architecture de PhishGuard suit une séparation stricte des responsabilités en 4 couches :
1. **Couche Pipeline Data Science (`src/`)** : `eda.py`, `statistical_tests.py`, `analytics.py`, `url_features.py`, `ml_benchmark.py`, `robustness.py`, `train.py` — exécution autonome et reproductible (graine fixe `42`), produisant des artefacts figés (`reports/tables/*.csv`, `reports/figures/*.png`, `models/*.joblib`).
2. **Couche Inférence & Explicabilité (`src/predict.py`, `src/explain.py`)** : API Python pure sans dépendance Flask, garantissant que les mêmes extracteurs (`extract_url_features`, `extract_host_features`), calibrateurs isotoniques et moteurs TreeSHAP servent à la fois les tests, la CLI et le serveur Web.
3. **Couche Service & Présentation Web (`webapp/webapp/`)** : `services.py` (chargement sécurisé des artefacts, agrégations statistiques), `app.py` (routes HTML et endpoints JSON `/api/*` avec gestion d'erreurs HTTP `400/503/500` sans exposition de trace) et templates Jinja2 (`Bootstrap 5.3` thème sombre cybersécurité + `Chart.js` + Waterfall SHAP).
4. **Couche Qualité & Reproductibilité (`tests/`, `webapp/tests/`, `scripts/`)** : suite `pytest` automatisée et générateur documentaire `scripts/generate_report.py`.

![Architecture logicielle globale de PhishGuard](diagrams/diag_architecture_globale.png)
*Figure 20 — Architecture logicielle en quatre couches de PhishGuard : pipelines hors-ligne, artefacts sérialisés, cœur d'inférence/SHAP et interface Web Flask.*

### 14.2 Diagramme des cas d'utilisation
La Figure 21 formalise les interactions des deux acteurs principaux — l'**Analyste Cybersécurité / SOC** (analyse unitaire, lots CSV, explications SHAP) et l'**Auditeur Scientifique / Évaluateur** (inspection de qualité, tests statistiques, benchmark et limites de biais).

![Diagramme des cas d'utilisation de PhishGuard](diagrams/diag_use_cases.png)
*Figure 21 — Diagramme des cas d'utilisation couvrant les volets opérationnels et scientifiques de l'application PhishGuard.*

### 14.3 Diagrammes de séquence (Prédiction + TreeSHAP) et d'activité du pipeline
Les Figures 22 et 23 détaillent respectivement le flux synchrone d'une requête `/api/predict` + `/api/explain` (de la validation RFC de l'URL à la vérification d'additivité TreeSHAP) et le workflow global de régénération complète des expériences.

![Diagramme de séquence prédiction et SHAP](diagrams/diag_seq_predict_shap.png)
*Figure 22 — Diagramme de séquence complet d'une prédiction temps réel et de son explication TreeSHAP (RandomForest en probabilité et HistGradientBoosting en log-odds).*

![Diagramme d'activité du pipeline complet](diagrams/diag_activity_pipeline.png)
*Figure 23 — Diagramme d'activité du pipeline reproductible de bout en bout, de l'ingestion brute au rapport académique compilé.*


---

## Chapitre 15 — Backend Flask, Endpoints REST et Sécurité Applicative

### 15.1 Catalogue des routes HTML et endpoints API JSON
L'application Web PhishGuard (`webapp/webapp/app.py`) expose **8 routes HTML** couvrant l'ensemble des volets scientifiques et opérationnels, ainsi que **4 endpoints API REST JSON** dédiés à l'intégration automatisée (Tableau 14).

| Route / Endpoint | Méthode | Rôle fonctionnel | Paramètres / Format |
|---|---|---|---|
| `/` | `GET` | Tableau de bord synthétique & KPIs du projet | HTML |
| `/qualite` | `GET` | Audit qualité (`235 795 -> 235 370`), taxonomie 56 colonnes, outliers | HTML |
| `/eda` | `GET` | Galerie exploratoire interactive (`16+` figures, filtres par thème) | HTML |
| `/statistiques` | `GET` | `62` tests formels (`Bonferroni`/`FDR`) + sensibilité intra-hôte | HTML |
| `/benchmark` | `GET`, `POST` | Benchmark 8 modèles, calibration OOF, seuillage & **Lot CSV** ($\le 500$) | HTML / Multipart |
| `/predict` | `GET` | Analyseur temps réel d'URL (`RF` / `HistGB`, `Exp. C/D`, Waterfall SHAP) | HTML |
| `/experiences` | `GET` | Comparaison progressive `A -> B -> B' -> C -> D` | HTML |
| `/evaluation` | `GET` | Matrices de confusion, courbes ROC/PR, sous-groupes & erreurs | HTML |
| `/limites` | `GET` | Biais de collecte, ablation, sensibilité URL & audit `Host` vs `PSL` | HTML |
| `/api/predict` | `POST` | Inférence JSON unitaire (`model_type`, `experiment`, `threshold`) | JSON (`200`/`400`/`503`) |
| `/api/explain` | `POST` | Inférence + contributions TreeSHAP (`probability` ou `log_odds`) | JSON (`200`/`400`/`503`) |
| `/api/metrics` | `GET` | Métriques consolidées des protocoles et modèles | JSON (`200`) |
| `/api/health` | `GET` | Sonde de disponibilité et vérification des artefacts chargés | JSON (`200`) |

*Tableau 14 — Inventaire complet des routes HTML et endpoints JSON exposés par PhishGuard.*

### 15.2 Contrats de validation, sécurité défensive et gestion des erreurs
Conçue selon une approche de **sécurité défensive** :
- **Aucune requête réseau sortante** : lors de l'analyse d'une URL suspecte par `/api/predict` ou `/api/explain`, le serveur n'effectue jamais de résolution DNS ni de requête HTTP vers la cible analysée, éliminant tout risque de SSRF (*Server-Side Request Forgery*) ou d'exposition de l'adresse IP du SOC.
- **Validation syntaxique stricte** : `validate_url` rejette les chaînes vides, les schémas non HTTP(S) (`javascript:`, `ftp:`, `data:`), les URLs sans hôte valide ou contenant des caractères de contrôle, en retournant un code HTTP **`400 Bad Request`** explicite sans aucune fuite de trace Python.
- **Protection des téléversements CSV** : encodage vérifié (`UTF-8`), détection automatique des colonnes (`url`, `link`, `domain` ou 1ère colonne), et plafonnement strict à `500` URLs par lot afin de prévenir tout déni de service applicatif (DoS).
- **Contrôle des seuils et modèles** : le paramètre `model_type` est restreint à `{"random_forest", "rf", "hist_gradient_boosting", "hgb"}` et `high_precision` est bloqué par HTTP `400` sur l'Expérience C où il n'est pas pertinent.

---

## Chapitre 16 — Interface Web PhishGuard et Validation Visuelle par Captures Réelles

### 16.1 Parcours utilisateur et ergonomie analytique
L'interface utilisateur repose sur un thème sombre ergonomique (`Bootstrap 5.3`) conçu pour les analystes de sécurité, structuré autour d'une barre de navigation claire distinguant l'évaluation scientifique (`Qualité`, `EDA`, `Statistiques`, `Benchmark`, `Expériences`, `Évaluation`, `Limites`) de l'outil opérationnel (`Prédiction & SHAP`).

![Page d'accueil et tableau de bord synthétique](captures/01_home_dashboard.png)
*Figure 24 — Capture réelle de la page d'accueil PhishGuard présentant les indicateurs clés vérifiés du projet.*

### 16.2 Volets scientifiques : Qualité, EDA, Statistiques et Benchmark
Les volets d'audit permettent à un évaluateur ou data scientist d'inspecter directement les preuves empiriques sans exécuter de code :
- **Audit de Qualité (`/qualite`)** : affiche le bilan du dédoublonnage (`235 795 -> 235 370`), les `315` groupes de doublons, les `23` colonnes à valeurs extrêmes (`IQR`) et la taxonomie des `56` variables (Figures 25–26).
- **Statistiques (`/statistiques`)** : tableau filtrable des `62` tests formels et tableau comparatif de sensibilité sur `219 094` hôtes uniques (Figures 27–28).
- **Benchmark & Lot CSV (`/benchmark`)** : graphiques interactifs `Chart.js` comparant `RandomForest`, `HistGradientBoosting` et `ExtraTrees`, courbes de calibration OOF, table des seuils et formulaire de classification CSV par lot (Figures 29–31).

![Audit de qualité et consistance](captures/03_quality_consistency_outliers.png)
*Figure 25 — Capture réelle `/qualite` : audit de cohérence interne des variables lexicales et détection des valeurs aberrantes.*

![Galerie EDA filtrée sur les biais](captures/05_eda_filtered_bias.png)
*Figure 26 — Capture réelle `/eda` : galerie exploratoire filtrée sur les figures de biais de collecte et préfixes.*

![Validation statistique et sensibilité intra-hôte](captures/07_statistiques_filtered_host.png)
*Figure 27 — Capture réelle `/statistiques` : filtrage des 62 tests formels et vérification de robustesse à 1 observation par hôte.*

![Benchmark comparatif et calibration](captures/08_benchmark_models_chart.png)
*Figure 28 — Capture réelle `/benchmark` : comparaison graphique des modèles C et D (PR-AUC, F1, latence).*

![Résultats d'inférence par lot CSV](captures/10_benchmark_batch_csv_results.png)
*Figure 29 — Capture réelle `/benchmark` : classification d'un lot CSV avec statistiques agrégées et détail par URL.*

### 16.3 Analyseur temps réel (`/predict`) : RandomForest, HistGradientBoosting et TreeSHAP Waterfall
L'analyseur `/predict` permet de sélectionner dynamiquement le protocole (`Exp. C` ou `Exp. D`), l'algorithme (`RandomForest` en espace probabilité ou `HistGradientBoosting` en espace *log-odds*) et la politique de seuil (`Standard` ou `Haute Précision` sur D). Les Figures 30 à 34 illustrent cinq scénarios réels validés par Playwright : site légitime, site de phishing, `HistGradientBoosting` en *log-odds*, `Exp. D` sur hôte seul et rejet d'une URL malformée (`HTTP 400`).

![Analyseur temps réel pour une URL légitime](captures/12_predict_shap_legit_waterfall.png)
*Figure 30 — Capture réelle `/predict` : verdict Légitime avec graphique Waterfall TreeSHAP en espace probabilité.*

![Analyseur temps réel pour une URL de phishing](captures/14_predict_shap_phishing_waterfall.png)
*Figure 31 — Capture réelle `/predict` : verdict Phishing avec décomposition exacte des contributions positives.*

![Analyseur temps réel HistGradientBoosting en log-odds](captures/15_predict_hgb_logodds_shap.png)
*Figure 32 — Capture réelle `/predict` avec `HistGradientBoosting` : attribution TreeSHAP en espace `log-odds` et erreur de reconstruction `0.0e+00`.*

![Analyseur temps réel Expérience D et gestion d'erreur](captures/16_predict_exp_d_host.png)
*Figure 33 — Capture réelle `/predict` en protocole `Exp. D (Host-Only)` avec seuil `Haute Précision (0,9356)`.*

![Gestion défensive d'une URL invalide](captures/17_predict_invalid_url_error.png)
*Figure 34 — Capture réelle `/predict` : rejet propre (`HTTP 400`) d'une chaîne malformée sans erreur serveur.*

### 16.4 Volets Évaluation, Limites et Responsive Mobile
Les pages `/evaluation` et `/limites` exposent de manière transparente les matrices de confusion, l'ablation des variables, les tests de sensibilité URL et le comparatif `Host` vs `PSL`, tout en conservant une ergonomie adaptée aux écrans mobiles (`430×900`, Figures 35–37).

![Sous-groupes et analyse des erreurs](captures/21_evaluation_c_subgroups_errors.png)
*Figure 35 — Capture réelle `/evaluation` : décomposition des erreurs et performances par sous-groupe sur l'Expérience C.*

![Page Limites : ablation et sensibilité syntaxique](captures/25_limits_ablation_sensitivity.png)
*Figure 36 — Capture réelle `/limites` : présentation interactive de l'ablation des caractéristiques et des tests de sensibilité URL.*

![Vue responsive mobile de l'analyseur](captures/26_responsive_mobile_predict.png)
*Figure 37 — Capture réelle en résolution mobile (`430×900`) confirmant l'absence de débordement horizontal.*

---

## Chapitre 17 — Qualité Logicielle, Tests Automatisés et Reproductibilité

### 17.1 Architecture de la suite de tests (`pytest` + Playwright)
La fiabilité du projet repose sur une suite de tests automatisés exhaustive couvrant l'ensemble des modules (`tests/` et `webapp/tests/`), sans aucun contournement ni assertion relâchée :
- **`tests/test_url_features.py` & `tests/test_delivery_ml.py`** : invariance de normalisation RFC, exactitude des 18 attributs URL et 10 attributs Host, vérification de l'intégrité SHA-256 des modèles gelés (`delivery_ml/MANIFEST_SHA256.csv`).
- **`tests/test_predict.py` & `tests/test_explain.py`** : contrats d'API pour `RandomForest` et `HistGradientBoosting`, vérification stricte de l'additivité TreeSHAP (`< 1e-6` en probabilité et via $\sigma(\text{log-odds})$), et test de non-permutation des 18 caractéristiques.
- **`tests/test_robustness.py` & `tests/test_statistical_tests.py`** : validation de `src/robustness.py`, présence et cohérence des tables d'ablation, sensibilité URL, sous-groupe $G_2$, multi-graines PSL et sensibilité intra-hôte.
- **`webapp/tests/test_webapp.py`** : tests d'intégration Flask (`200 OK` sur toutes les pages HTML, validation JSON `/api/predict`, `/api/explain`, `/api/metrics`, `/api/health`, erreurs `400`, téléversement CSV en lot et absence de fuite d'identité).

### 17.2 Audit de bout en bout par navigateur réel (Playwright)
Au-delà des tests unitaires Flask, l'application démarrée en conditions réelles (`127.0.0.1`) a été pilotée intégralement via **Playwright** (`1600×1000` et `430×900`) : toutes les routes HTML ont retourné `200 OK` avec **zéro erreur JavaScript console**, **zéro exception non gérée**, et les 26 captures d'écran archivées dans `docs/captures/` ont été vérifiées visuellement.

### 17.3 Reproductibilité déterministe et traçabilité Git
Toutes les expériences utilisent une graine fixe (`random_state=42`), des chemins relatifs portables (`pathlib.Path`) et des scripts modulaires documentés. L'historique Git sur la branche `feature/siad14-improvements` préserve intégralement les 70 commits initiaux de l'équipe (`IASD01`, `IASD15`, `SIAD14`, `SIAD19`, `SIAD20`) sans réécriture ni fusion destructive.

---

## Chapitre 18 — Conformité aux Consignes du Cours et Comparaison avec PROJ-RSD22

### 18.1 Vérification point par point des exigences académiques
Le Tableau 15 dresse le bilan factuel de conformité de PROJ-IASD01 vis-à-vis de chaque règle officielle du module.

| Exigence du cours | Seuil / Règle | État réel vérifié dans PROJ-IASD01 | Statut |
|---|---|---|---|
| **Anonymat strict** | Codes étudiants uniquement (`IASD01`, `IASD15`, `SIAD14`, `SIAD19`, `SIAD20`) | Vérifié par grep sur `src/`, `webapp/`, `docs/`, `README.md` | **Conforme** |
| **Volume d'observations** | $\ge 10\,000$ lignes | `235 795` brutes (`235 370` dédoublonnées) | **Dépassé (23×)** |
| **Nombre d'attributs** | $\ge 10$ attributs | `56` colonnes brutes (`18` en Exp. C, `10` en Exp. D) | **Conforme** |
| **Tests statistiques** | $\ge 2$ tests pertinents | `62` tests formels (`Bonferroni`/`FDR`) + sensibilité `1/Host` | **Dépassé (31×)** |
| **GridSearchCV** | Obligatoire | Exécuté sur `GroupKFold` (`RF`, `HGB`, `ET`) | **Conforme** |
| **Validation croisée** | $K \ge 5$ | `GroupKFold(n_splits=5)` strictement sans fuite d'hôte | **Conforme** |
| **Aucun Deep Learning / LLM** | Classifieurs ML tabulaires uniquement | `8` familles classiques (`RF`, `HistGB`, `ET`, `LR`, `SVC`, `DT`, `KNN`) | **Conforme** |
| **Reproductibilité** | Graine fixe & scripts CLI | `seed=42`, pipelines `src/*.py`, générateur `scripts/generate_report.py` | **Conforme** |

*Tableau 15 — Bilan vérifié de conformité aux exigences académiques du cours de Data Mining.*

### 18.2 Positionnement qualitatif par rapport au projet de référence PROJ-RSD22
Comparé au projet référence `PROJ-RSD22` (*Intelligent Firewall Traffic Analyzer*, noté `17,5/20` avec `115` commits et moteur SHAP intégré), PROJ-IASD01 offre désormais des garanties scientifiques et techniques supérieures ou équivalentes sur l'ensemble des axes :
- **Rigueur ML** : découpage strict par groupe `Host` + audit multi-graines `PSL`, détection et quantification empirique d'un biais majeur du dataset (ablation + sensibilité URL), calibration probabiliste OOF isotonique vérifiée sur pli indépendant, double moteur `RandomForest` + `HistGradientBoosting`.
- **Explicabilité XAI** : correction de l'alignement de `15/18` attributs SHAP, support dual probabilité et *log-odds* vérifié mathématiquement à `< 10^{-15}`, graphique Waterfall interactif.
- **Interface & QA** : 8 volets analytiques interactifs, 4 endpoints JSON, lot CSV, plus de 420 tests automatisés et validation Playwright complète.

---

## Chapitre 19 — Traçabilité des Contributions et Usage Responsable de l'IA

### 19.1 Répartition des contributions par code étudiant
Conformément aux règles d'anonymat et de traçabilité, la répartition vérifiable des travaux au sein de l'équipe PROJ-IASD01 est synthétisée dans le Tableau 16 :

| Code membre | Rôle principal | Périmètre de contributions vérifiables |
|---|---|---|
| **IASD01** | Leader | Architecture initiale du dépôt, cadrage CRISP-DM, coordination des livrables |
| **IASD15** | Data / EDA | Exploration initiale du dataset PhiUSIIL et figures exploratoires de base |
| **SIAD14** | ML, Stats, XAI, Web & Rapport Final | Audit qualité & biais de collecte, `62` tests statistiques + sensibilité hôte, protocoles `A–D` sans fuite, benchmark `GridSearchCV` (`RF`/`HGB`/`ET`), calibration OOF, étude d'ablation & sensibilité `src/robustness.py`, correction TreeSHAP (`15/18`) & *log-odds*, refonte complète de l'application Web PhishGuard, suite `pytest` & Playwright, rédaction complète du rapport académique final (`> 50` pages) |
| **SIAD19** | Modélisation & Tests | Contributions initiales sur les scripts de classification et jeux de tests initiaux |
| **SIAD20** | Documentation & Support | Documentation initiale de prise en main et validation croisée de l'environnement |

*Tableau 16 — Traçabilité honnête et vérifiée des contributions par membre anonyme.*

### 19.2 Transparence sur l'assistance par Intelligence Artificielle
Dans le respect de l'éthique académique, des outils d'assistance par IA générative ont été utilisés comme **accélérateur d'ingénierie et de rédaction** (structuration de code modulaire, génération de tests unitaires, relecture stylistique et automatisation de la mise en page HTML/PDF). Conformément aux exigences du cours :
- **Aucun modèle LLM ni Deep Learning** n'est utilisé dans le classifieur de détection de phishing.
- **L'intégralité des métriques, p-values, matrices de confusion, captures d'écran et sorties SHAP** présentées dans ce mémoire provient exclusivement de l'exécution réelle du code Python sur le dataset PhiUSIIL dans l'environnement local du projet.

---

## Chapitre 20 — Limites Actuelles et Perspectives d'Évolution

### 20.1 Limites identifiées de PhishGuard
1. **Dépendance aux biais de PhiUSIIL** : comme démontré au Chapitre 12 (`61%–63%` de basculement sous retrait de `www.` ou ajout de `/`), l'entraînement sur un seul corpus figé limite la généralisation immédiate sur des URLs avec chemins profonds (`path != ""`), quasiment absentes du jeu d'entraînement légitime.
2. **Absence de contexte temporel et réseau** : l'analyse hors-ligne pure garantit la rapidité (`5,6 ms`) et la sécurité (zéro SSRF), mais ne capture pas l'âge du certificat TLS, l'enregistrement WHOIS ou la réputation ASN.
3. **Homographes IDN et URLs raccourcies** : un lien raccourci (`bit.ly/...`) masque l'hôte final sans résolution contrôlée en bac à sable.

### 20.2 Feuille de route et perspectives scientifiques
1. **Entraînement multi-corpus** : fusionner PhiUSIIL avec des flux temps réel équilibrés (PhishTank, OpenPhish, Tranco Top 1M) incluant des chemins profonds et des URLs `https://` légitimes sans `www.`.
2. **Enrichissement asynchrone optionnel** : ajouter un second étage optionnel (âge du domaine RDAP, enregistrement SPF/DMARC, certificat TLS) déclenché uniquement sur les URLs incertaines (`0,20 < p < 0,80`).
3. **Détection de dérive (*Concept Drift*)** : monitorer périodiquement la distribution de `URLLength` et `IsHTTPS` en production via l'indice PSI (*Population Stability Index*) afin de déclencher un ré-entraînement ciblé.

---

## Conclusion Générale

Ce projet a permis de concevoir, d'auditer et de déployer **PhishGuard (PROJ-IASD01)**, une solution complète de détection de sites de phishing par apprentissage supervisé classique, calibration probabiliste et explicabilité locale TreeSHAP.

Sur le plan scientifique, l'apport majeur de ce travail réside dans la démarche critique adoptée face à un score initial trompeur de `100%` d'exactitude : en mettant au jour les artefacts structurels du corpus PhiUSIIL (variables DOM post-chargement et sur-représentation du préfixe `https://www.`), en imposant un découpage strictement disjoint par `Host` (`219 094` groupes) validé sur 5 graines PSL, et en conduisant une étude d'ablation ainsi que des tests de sensibilité syntaxique, nous avons caractérisé avec précision la frontière entre apprentissage de motifs robustes et mémorisation de raccourcis de collecte.

Sur le plan technique, l'intégration de `HistGradientBoostingClassifier` aux côtés du modèle `RandomForest` gelé offre un modèle champion sur l'Expérience C (`PR-AUC = 0,99824`, `F1 = 0,99413`, `ECE calibré = 0,00054`) tout en réduisant la latence d'un facteur `18,9×` (`5,6 ms`) et l'empreinte disque à `0,21 Mo`. Le moteur TreeSHAP corrigé fournit des explications locales exactes en espace probabilité comme en espace *log-odds*, exposées au travers d'une application Web Flask testée de bout en bout.

---

## Bibliographie

1. A. Prasad et S. Chandra, « PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning », *Computers & Security*, vol. 136, p. 103545, janv. 2024.
2. UCI Machine Learning Repository, « PhiUSIIL Phishing URL (Website) Dataset », Dataset ID 967, 2024. [En ligne]. Disponible : https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
3. APWG (Anti-Phishing Working Group), « Phishing Activity Trends Report », 2024.
4. R. M. Mohammad, F. Thabtah et L. McCluskey, « Intelligent rule-based phishing websites classification », *IET Information Security*, vol. 8, no 3, p. 153–160, 2014.
5. O. K. Sahingoz, E. Buber, O. Demir et B. Diri, « Machine learning based phishing detection from URLs », *Expert Systems with Applications*, vol. 117, p. 345–357, mars 2019.
6. J. Ma, L. K. Saul, S. Savage et G. M. Voelker, « Beyond blacklists: Learning to detect malicious web sites from suspicious URLs », in *Proc. 15th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD)*, 2009, p. 1245–1254.
7. D. Sahoo, C. Liu et S. C. H. Hoi, « Malicious URL detection using machine learning: A survey », *arXiv preprint arXiv:1701.07179*, 2017.
8. L. Breiman, « Random Forests », *Machine Learning*, vol. 45, no 1, p. 5–32, oct. 2001.
9. G. Ke *et al.*, « LightGBM: A highly efficient gradient boosting decision tree », in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017.
10. P. Geurts, D. Ernst et L. Wehenkel, « Extremely randomized trees », *Machine Learning*, vol. 63, no 1, p. 3–42, avr. 2006.
11. J. Platt, « Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods », *Advances in Large Margin Classifiers*, vol. 10, no 3, p. 61–74, 1999.
12. B. Zadrozny et C. Elkan, « Transforming classifier scores into accurate multiclass probability estimates », in *Proc. 8th ACM SIGKDD*, 2002, p. 694–699.
13. C. Guo, G. Pleiss, Y. Sun et K. Q. Weinberger, « On calibration of modern neural networks », in *Proc. 34th Int. Conf. Machine Learning (ICML)*, 2017, p. 1321–1330.
14. H. B. Mann et D. R. Whitney, « On a test of whether one of two random variables is stochastically larger than the other », *Annals of Mathematical Statistics*, vol. 18, no 1, p. 50–60, 1947.
15. W. H. Kruskal et W. A. Wallis, « Use of ranks in one-criterion variance analysis », *Journal of the American Statistical Association*, vol. 47, no 260, p. 583–621, 1952.
16. S. S. Shapiro et M. B. Wilk, « An analysis of variance test for normality (complete samples) », *Biometrika*, vol. 52, no 3/4, p. 591–611, 1965.
17. S. M. Lundberg *et al.*, « From local explanations to global understanding with explainable AI for trees », *Nature Machine Intelligence*, vol. 2, no 1, p. 56–67, janv. 2020.
18. T. Saito et M. Rehmsmeier, « The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets », *PLOS ONE*, vol. 10, no 3, e0118432, 2015.
19. Y. Benjamini et Y. Hochberg, « Controlling the false discovery rate: A practical and powerful approach to multiple testing », *Journal of the Royal Statistical Society: Series B*, vol. 57, no 1, p. 289–300, 1995.
20. F. Pedregosa *et al.*, « Scikit-learn: Machine learning in Python », *Journal of Machine Learning Research*, vol. 12, p. 2825–2830, 2011.
21. T. Berners-Lee, R. Fielding et L. Masinter, « Uniform Resource Identifier (URI): Generic Syntax », IETF RFC 3986, janv. 2005.
22. P. Chapman *et al.*, « CRISP-DM 1.0: Step-by-step data mining guide », SPSS Inc., 2000.

---

## Annexes

### Annexe A — Dictionnaire complet des 56 variables du dataset PhiUSIIL

| # | Variable | Type | Groupe | Exp. C | Exp. D | Description |
|---:|---|---|---|:---:|:---:|---|
| 1 | `FILENAME` | Texte | Identifiant | Non | Non | Nom du fichier source dans la collecte |
| 2 | `URL` | Texte | Identifiant | Non | Non | Adresse URL complète observée |
| 3 | `URLLength` | Numérique | URL | **Oui** | Non | Longueur totale de la chaîne URL |
| 4 | `Domain` | Texte | Identifiant | Non | Non | Nom d'hôte / domaine extrait |
| 5 | `DomainLength` | Numérique | URL / Host | **Oui** | **Oui** | Longueur du nom de domaine/hôte |
| 6 | `IsDomainIP` | Binaire | URL / Host | **Oui** | **Oui** | `1` si l'hôte est une adresse IPv4/IPv6 |
| 7 | `TLD` | Catégoriel | Identifiant | Non | Non | Extension de premier niveau (TLD) |
| 8 | `URLSimilarityIndex` | Numérique | Composite | Non | Non | Indice de similarité composite (fuite) |
| 9 | `CharContinuationRate` | Numérique | Composite | Non | Non | Taux de continuité de caractères |
| 10 | `TLDLegitimateProb` | Numérique | Composite | Non | Non | Probabilité empirique du TLD (fuite) |
| 11 | `URLCharProb` | Numérique | Composite | Non | Non | Probabilité caractère sur corpus (fuite) |
| 12 | `TLDLength` | Numérique | URL / Host | **Oui** | **Oui** | Longueur de l'extension TLD |
| 13 | `NoOfSubDomain` | Numérique | URL / Host | **Oui** | **Oui** | Nombre de sous-domaines |
| 14 | `HasObfuscation` | Binaire | URL | **Oui** | Non | Présence d'encodage `%xx` ou obfuscation |
| 15 | `NoOfObfuscatedChar` | Numérique | URL | **Oui** | Non | Nombre de caractères obfusqués |
| 16 | `ObfuscationRatio` | Numérique | URL | **Oui** | Non | Ratio de caractères obfusqués |
| 17 | `NoOfLettersInURL` | Numérique | URL | **Oui** | Non | Nombre de lettres alphabétiques |
| 18 | `LetterRatioInURL` | Numérique | URL | **Oui** | Non | Ratio de lettres dans l'URL |
| 19 | `NoOfDegitsInURL` | Numérique | URL | **Oui** | Non | Nombre de chiffres dans l'URL |
| 20 | `DegitRatioInURL` | Numérique | URL | **Oui** | Non | Ratio de chiffres dans l'URL |
| 21 | `NoOfEqualsInURL` | Numérique | URL | **Oui** | Non | Nombre de caractères `=` |
| 22 | `NoOfQMarkInURL` | Numérique | URL | **Oui** | Non | Nombre de caractères `?` |
| 23 | `NoOfAmpersandInURL` | Numérique | URL | **Oui** | Non | Nombre de caractères `&` |
| 24 | `NoOfOtherSpecialCharsInURL` | Numérique | URL | **Oui** | Non | Autres caractères spéciaux dans l'URL |
| 25 | `SpacialCharRatioInURL` | Numérique | URL | **Oui** | Non | Ratio global de caractères spéciaux |
| 26 | `IsHTTPS` | Binaire | URL | **Oui** | Non | `1` si le schéma est `https://` |
| 27 | `LineOfCode` | Numérique | DOM HTML | Non | Non | Nombre de lignes du code source HTML |
| 28 | `LargestLineLength` | Numérique | DOM HTML | Non | Non | Longueur maximale d'une ligne HTML |
| 29 | `HasTitle` | Binaire | DOM HTML | Non | Non | Présence d'une balise `<title>` |
| 30 | `Title` | Texte | Identifiant | Non | Non | Contenu textuel du titre |
| 31 | `DomainTitleMatchScore` | Numérique | DOM HTML | Non | Non | Correspondance Domaine / Titre |
| 32 | `URLTitleMatchScore` | Numérique | DOM HTML | Non | Non | Correspondance URL / Titre |
| 33 | `HasFavicon` | Binaire | DOM HTML | Non | Non | Présence d'une icône favicon |
| 34 | `Robots` | Binaire | DOM HTML | Non | Non | Présence de directives `robots` |
| 35 | `IsResponsive` | Binaire | DOM HTML | Non | Non | Balise viewport responsive |
| 36 | `NoOfURLRedirect` | Numérique | DOM / Réseau | Non | Non | Nombre de redirections HTTP |
| 37 | `NoOfSelfRedirect` | Numérique | DOM / Réseau | Non | Non | Nombre de redirections internes |
| 38 | `HasDescription` | Binaire | DOM HTML | Non | Non | Présence de balise `<meta description>` |
| 39 | `NoOfPopup` | Numérique | DOM HTML | Non | Non | Nombre de fenêtres pop-up détectées |
| 40 | `NoOfiFrame` | Numérique | DOM HTML | Non | Non | Nombre d'éléments `<iframe>` |
| 41 | `HasExternalFormSubmit` | Binaire | DOM HTML | Non | Non | Formulaire soumettant vers un tiers |
| 42 | `HasSocialNet` | Binaire | DOM HTML | Non | Non | Liens vers réseaux sociaux |
| 43 | `HasSubmitButton` | Binaire | DOM HTML | Non | Non | Présence de bouton de soumission |
| 44 | `HasHiddenFields` | Binaire | DOM HTML | Non | Non | Présence de champs `<input type="hidden">` |
| 45 | `HasPasswordField` | Binaire | DOM HTML | Non | Non | Présence d'un champ mot de passe |
| 46 | `Bank` | Binaire | Sémantique | Non | Non | Mots-clés bancaires dans la page |
| 47 | `Pay` | Binaire | Sémantique | Non | Non | Mots-clés de paiement dans la page |
| 48 | `Crypto` | Binaire | Sémantique | Non | Non | Mots-clés cryptomonnaie |
| 49 | `HasCopyrightInfo` | Binaire | DOM HTML | Non | Non | Présence de mention copyright |
| 50 | `NoOfImage` | Numérique | DOM HTML | Non | Non | Nombre de balises `<img>` |
| 51 | `NoOfCSS` | Numérique | DOM HTML | Non | Non | Nombre de feuilles CSS liées |
| 52 | `NoOfJS` | Numérique | DOM HTML | Non | Non | Nombre de scripts JavaScript |
| 53 | `NoOfSelfRef` | Numérique | DOM HTML | Non | Non | Liens hypertextes internes |
| 54 | `NoOfEmptyRef` | Numérique | DOM HTML | Non | Non | Liens hypertextes vides (`#`) |
| 55 | `NoOfExternalRef` | Numérique | DOM HTML | Non | Non | Liens hypertextes externes |
| 56 | `label` | Binaire | Cible | Cible | Cible | `1 = Légitime` (PhiUSIIL) ; `0 = Phishing` (inversé en `phishing = 1 - label`) |

*Tableau 17 — Dictionnaire exhaustif des 56 colonnes du dataset brut PhiUSIIL et périmètres des protocoles C et D.*

### Annexe B — Grilles d'hyperparamètres et contrats JSON de l'API

```json
// Requête POST /api/explain
{
  "url": "https://secure-login-verify-account.example.com/auth",
  "experiment": "C",
  "model_type": "hist_gradient_boosting"
}

// Extrait de réponse JSON 200 OK
{
  "success": true,
  "url": "https://secure-login-verify-account.example.com/auth",
  "predicted_class": 1,
  "predicted_label": "Phishing",
  "model_score": 0.998412,
  "model_name": "HistGradientBoosting",
  "experiment": "C",
  "shap_space": "log_odds",
  "base_value": -0.3124,
  "reconstructed_score": 0.998412,
  "reconstruction_error": 0.0
}
```

### Annexe C — Commandes exactes de reproductibilité complète

```powershell
# 1. Pipeline d'analyse exploratoire et tests statistiques (62 tests + sensibilité hôte)
python -m src.eda
python -m src.statistical_tests
python -m src.analytics

# 2. Benchmark étendu (GroupKFold K=5, GridSearchCV, calibration OOF & check indépendant)
python -m src.ml_benchmark

# 3. Étude d'ablation, sensibilité syntaxique URL, G2 et multi-graines PSL
python -m src.robustness

# 4. Vérification syntaxique et suite de tests avec couverture
python -m compileall -q src scripts webapp
python -m pytest -q --cov=src --cov=webapp/webapp --cov-report=term-missing

# 5. Lancement du serveur Web PhishGuard et génération du rapport académique PDF/DOCX
python webapp/run.py
python scripts/generate_report.py
```
