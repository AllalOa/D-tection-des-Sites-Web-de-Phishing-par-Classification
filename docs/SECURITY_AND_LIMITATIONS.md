# Sécurité, Limites Scientifiques et Biais — PROJ-IASD01

## 1. Conception défensive et sécurité applicative
- **Analyse strictement passive hors-ligne** : l'inférence (`Exp. C` et `Exp. D`) ne réalise **aucune requête HTTP/DNS** vers l'URL soumise, éliminant les risques de SSRF, de téléchargement de charge malveillante ou de notification d'un attaquant.
- **Validation stricte des entrées** : longueur maximale `2 048` caractères, limitation des lots CSV à `500` lignes et `3 Mo`, schéma restreint à `http`/`https` en Exp. C.
- **Durcissement Web (Flask)** : en-têtes `Content-Security-Policy` (`default-src 'self'`), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store` sur `/api/*`, aucune fuite de stacktrace vers le client.

## 2. Limites scientifiques connues du corpus PhiUSIIL

1. **Raccourci structurel `https://www.` (Exp. C)** :
   - Dans PhiUSIIL, **100 %** des sites légitimes commencent par `https://www.` contre seulement **2,4 %** des sites de phishing. Une simple règle `https://www.` atteint déjà `F1 = 0.9880`.
   - Conséquence sur le sous-groupe nu **G2** (`https://www.<domaine>/`, sans chemin ni paramètres, `27 252` URLs de test) : la `PR-AUC` de l'Exp. C chute à `0.5521` (`RandomForest`) et `0.5852` (`HistGradientBoosting`). En ablation (`src/robustness.py`), retirer les signaux corrélés au préfixe/longueur (`C_no_prefix_len_14`) fait chuter la `PR-AUC` globale à `0.8745` (`G2: 0.2403`), et l'ajout/retrait d'un slash terminal `/` ou du préfixe `www.` provoque respectivement `63,3%` et `61,2%` de basculements sur échantillon stratifié (`n = 1 000`).
2. **Biais des variables HTML/Page (`Exp. A, B, B'`)** :
   - `61,8 %` des pages de phishing ont `LineOfCode <= 20` et `83,5 %` ont `NoOfImage = 0` (vs `0,0 %` et `1,0 %` pour les sites légitimes), traduisant la collecte de pages inactives ou bloquées lors de la création du dataset.
3. **Décalage de 6 variables URL dans le CSV d'origine (`s[:-1]`)** :
   - `URLLength`, `NoOfLettersInURL`, `LetterRatioInURL`, `DegitRatioInURL`, `NoOfOtherSpecialCharsInURL` et `SpacialCharRatioInURL` diffèrent du recalcul exact (`exact_match_pct` de `0 %` à `79,3 %` dans `feature_consistency_audit.csv`). L'Exp. C recalcule toutes ses 18 variables de façon identique entre entraînement et inférence pour éviter tout drift train/serving.
4. **Absence de validation temporelle et hébergement mutualisé (`eTLD+1`)** :
   - L'absence d'horodatage dans PhiUSIIL empêche un découpage chronologique. Par ailleurs, `1 559` domaines enregistrables `eTLD+1` se recoupent sous split `Host` (`domain_leakage_audit.csv`), ce qui affecte peu Exp. C (`-0,00001` PR-AUC) mais réduit Exp. D de `-2,91` pts PR-AUC.
