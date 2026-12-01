# Documentation des API REST — PhishGuard (PROJ-IASD01)

Toutes les routes `/api/*` retournent `application/json` avec `Cache-Control: no-store` et un en-tête `Content-Security-Policy` restrictif.

---

## 1. `POST /api/predict`
Classifie une URL (Exp. C) ou un nom d'hôte (Exp. D) hors-ligne.

**Corps JSON attendu :**
```json
{
  "url": "http://secure-paypal-login.suspicious-site.xyz/verify?id=12345&token=abc",
  "experiment": "C",
  "model_type": "random_forest",
  "threshold": "standard"
}
```
- `experiment` (optionnel, défaut `"C"`) : `"C"` (URL-Only, 18 variables) ou `"D"` (Host-Only, 10 variables). Les expériences `A`, `B` et `B_prime` retournent **HTTP 422**.
- `model_type` (optionnel, défaut `"random_forest"`) : `"random_forest"` / `"rf"` ou `"hist_gradient_boosting"` / `"hgb"`. Toute autre valeur retourne **HTTP 400**.
- `threshold` (optionnel) : `"standard"` (`0.5`), `"high_precision"` (`0.9352`, uniquement valide pour `"D"`), ou un flottant strictement compris dans `]0, 1[`.

**Réponse `200 OK` :**
```json
{
  "success": true,
  "url": "http://secure-paypal-login.suspicious-site.xyz/verify?id=12345&token=abc",
  "predicted_class": 1,
  "predicted_label": "phishing",
  "model_score": 1.0,
  "threshold_used": 0.5,
  "model_name": "RandomForest",
  "experiment": "C",
  "subgroup": null,
  "notes": [],
  "features": { "URLLength": 72, "IsHTTPS": 0, "..." : "..." }
}
```

---

## 2. `POST /api/explain`
Calcule la décomposition additive exacte **TreeSHAP** ($\phi_0 + \sum \phi_i = f(x)$), le risque calibré (régression isotonique OOF), l'interprétation textuelle des facteurs dominants et le graphique Waterfall cumulatif en PNG base64.

**Corps JSON attendu :**
```json
{
  "url": "https://www.python.org",
  "experiment": "C",
  "model_type": "hist_gradient_boosting"
}
```

**Réponse `200 OK` (champs clés — voir `shap_space` = `"probability"` pour `RandomForest` ou `"log_odds"` pour `HistGradientBoosting`) :**
```json
{
  "success": true,
  "url": "https://www.python.org",
  "experiment": "C",
  "model_name": "RandomForestClassifier",
  "predicted_class": 0,
  "verdict": "legitime",
  "predicted_proba": 0.0016,
  "raw_model_score": 0.0016,
  "calibrated_risk": 0.0029,
  "risk_level": "Faible",
  "base_value": 0.4279,
  "shap_sum": -0.4264,
  "reconstructed_proba": 0.0016,
  "additivity_error": 2.5e-15,
  "additivity_valid": true,
  "feature_order_verified": true,
  "fallback_features_used": [],
  "human_summary": "Verdict LEGITIME (score brut 0.0016, niveau de risque Faible)...",
  "contributions": { "IsHTTPS": -0.1633, "URLLength": -0.1462, "..." : "..." },
  "top_phishing_factors": [],
  "top_legitimate_factors": [
    {
      "feature": "IsHTTPS",
      "description": "Utilisation du protocole chiffré HTTPS (1 = oui, 0 = non)",
      "value": 1.0,
      "shap_value": -0.1633,
      "interpretation": "Utilisation du protocole chiffré HTTPS (1 = oui, 0 = non) (valeur = 1) : réduit le risque (profil légitime) (-0.1633)."
    }
  ],
  "plot_base64": "data:image/png;base64,..."
}
```

---

## 3. `GET /api/explain/global/<experiment>`
Retourne le classement global d'importance TreeSHAP (`mean_abs_shap`, `mean_signed_shap`, `std_shap`) pré-calculé sur `n = 500` observations de test pour `experiment` ∈ `{"C", "D"}`. Toute autre valeur retourne **HTTP 400**.

---

## 4. `GET /api/experiments` et `GET /health`
- `GET /api/experiments` : métriques scellées et source (`csv` vs `documentation`) des 5 protocoles `A`, `B`, `B_prime`, `C`, `D`.
- `GET /health` : état de santé HTTP `200`, disponibilité des modèles `.joblib` et origine des métriques.

---

## Codes d'erreur courants
- `400 Bad Request` : JSON malformé, URL vide, URL > 2048 caractères, schéma non HTTP/HTTPS en Exp. C, ou seuil invalide.
- `422 Unprocessable Entity` : demande d'inférence sur `A`, `B` ou `B_prime` (variables HTML requises).
- `503 Service Unavailable` : modèle `.joblib` manquant ou classifieur incompatible TreeExplainer.
