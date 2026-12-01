"""
src/explain.py — Moteur d'explicabilité locale et globale SHAP (TreeExplainer).
Projet : PROJ-IASD01 — Détection des sites de phishing par classification (IASD15 / SIAD14)

Fonctionnalités :
1. Extraction des contributions locales de Shapley via shap.TreeExplainer.
2. Alignement strict avec l'ordre réel des colonnes sorties par ColumnTransformer
   (correction du décalage entre log_features et pass_features).
3. Respect de la propriété d'additivité locale :
       phi_0 + sum(phi_i) == predict_proba(x)
4. Distinction claire entre prédiction, score brut, probabilité calibrée (OOF isotonique),
   valeur de base, contributions SHAP et interprétation en langage naturel.
5. Graphique Waterfall cumulatif réel (base64) et importance globale TreeSHAP.
"""

from __future__ import annotations

import base64
import io
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import (
    EXPERIMENT_FEATURES,
    HOST_FEATURES,
    MODELS_DIR,
    TABLES_DIR,
    URL_ONLY_FEATURES,
    get_experiment_tag,
)
from src.host_features import host_features
from src.predict import InvalidURLError, _validate_url
from src.url_features import compute_url_features

log = logging.getLogger("phishguard.explain")

# ── Dictionnaire d'interprétation humaine des descripteurs ─────────────────────
FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "URLLength": "Longueur totale de l'URL (caractères)",
    "DomainLength": "Longueur du nom de domaine principal",
    "IsDomainIP": "Présence d'une adresse IP brute à la place d'un domaine",
    "URLSimilarityIndex": "Indice de similarité avec les marques légitimes",
    "TLDLength": "Longueur de l'extension de premier niveau (TLD)",
    "NoOfSubDomain": "Nombre de sous-domaines (structure de l'hôte)",
    "HasObfuscation": "Présence d'encodage pourcentage (%xx) suspect",
    "NoOfLettersInURL": "Nombre total de lettres dans l'URL",
    "LetterRatioInURL": "Proportion de lettres par rapport à la longueur totale",
    "NoOfDegitsInURL": "Nombre total de chiffres numériques dans l'URL",
    "DegitRatioInURL": "Proportion de chiffres numériques dans l'URL",
    "NoOfEqualsInURL": "Nombre de caractères '=' (paramètres de requête)",
    "NoOfQMarkInURL": "Nombre de points d'interrogation '?' (requêtes)",
    "NoOfAmpersandInURL": "Nombre d'esperluettes '&' (paramètres multiples)",
    "NoOfOtherSpecialCharsInURL": "Nombre de caractères spéciaux inhabituels",
    "SpacialCharRatioInURL": "Ratio de caractères spéciaux dans l'URL",
    "IsHTTPS": "Utilisation du protocole chiffré HTTPS (1 = oui, 0 = non)",
    "ObfuscationRatio": "Ratio de masquage ou d'obfuscation de caractères",
    "NoOfObfuscatedChar": "Nombre absolu de séquences obfusquées (%xx)",
    "HostLength": "Longueur du nom d'hôte normalisé",
    "HostTLDLength": "Longueur du TLD de l'hôte",
    "HostNoOfSubDomain": "Nombre de sous-domaines de l'hôte (hors www.)",
    "HostIsIP": "Hôte constitué d'une adresse IP",
    "HostNoOfDigits": "Nombre de chiffres dans l'hôte",
    "HostDigitRatio": "Ratio de chiffres dans l'hôte",
    "HostNoOfLetters": "Nombre de lettres dans l'hôte",
    "HostLetterRatio": "Ratio de lettres dans l'hôte",
    "HostNoOfHyphens": "Nombre de tirets '-' dans l'hôte (typosquattage)",
    "HostLongestLabel": "Longueur du segment le plus long de l'hôte",
}


def _format_feature_value(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.3f}"


def _build_factor_interpretation(name: str, val: float, phi: float) -> str:
    desc = FEATURE_DESCRIPTIONS.get(name, name)
    direction = "augmente le risque de phishing" if phi > 0 else "réduit le risque (profil légitime)"
    return f"{desc} (valeur = {_format_feature_value(val)}) : {direction} ({phi:+.4f})."


class PhishExplainer:
    """
    Moteur d'attribution locale et globale basé sur shap.TreeExplainer pour les pipelines scikit-learn.
    """

    def __init__(
        self,
        experiment: str = "C",
        model_path: Optional[Path] = None,
        model_type: str = "random_forest",
    ):
        """Charge le pipeline scikit-learn, résout l'ordre réel des colonnes et initialise TreeExplainer."""
        self.experiment = experiment
        self.tag = get_experiment_tag(experiment)
        self.model_type = str(model_type or "random_forest").strip().lower()
        is_hgb = self.model_type in ("hgb", "hist_gradient_boosting", "histgradientboosting")

        if model_path is None:
            if is_hgb:
                self.model_path = MODELS_DIR / "advanced" / f"hgb_{self.tag}.joblib"
            else:
                self.model_path = MODELS_DIR / f"best_model_{self.tag}.joblib"
        else:
            self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Modèle introuvable pour l'expérience {experiment} : {self.model_path}"
            )

        self.pipeline = joblib.load(self.model_path)

        if hasattr(self.pipeline, "named_steps"):
            self.preprocessor = self.pipeline.named_steps.get("preprocessor")
            self.classifier = self.pipeline.named_steps.get("classifier") or self.pipeline.named_steps.get("clf")
        else:
            self.preprocessor = None
            self.classifier = self.pipeline

        if self.classifier is None:
            raise ValueError(f"Classifieur introuvable dans le pipeline {self.model_path}")

        if experiment in ("C", "URL_ONLY"):
            self.feature_names = list(URL_ONLY_FEATURES)
        elif experiment in ("D", "HOST_ONLY"):
            self.feature_names = list(HOST_FEATURES)
        else:
            self.feature_names = list(EXPERIMENT_FEATURES.get(self.tag, URL_ONLY_FEATURES))

        # Ordre exact des colonnes en sortie du ColumnTransformer (entrée réelle de self.classifier)
        self.transformed_feature_names = self._resolve_transformed_feature_names()

        try:
            self.explainer = shap.TreeExplainer(self.classifier)
        except Exception as exc:
            raise RuntimeError(
                f"Le classifieur {type(self.classifier).__name__} n'est pas compatible TreeExplainer : {exc}"
            ) from exc

        expected = self.explainer.expected_value
        if hasattr(expected, "__len__"):
            self.base_value = float(expected[1] if len(expected) > 1 else expected[0])
        else:
            self.base_value = float(expected)

        self.shap_space = (
            "log_odds"
            if "HistGradientBoosting" in type(self.classifier).__name__
            else "probability"
        )

        # Calibrateur OOF isotonique optionnel (pour distinguer score brut vs risque calibré)
        cal_suffix = "HistGradientBoosting" if self.shap_space == "log_odds" else "RandomForest"
        cal_path = MODELS_DIR / "calibrated" / f"calibrator_{self.tag}_{cal_suffix}.joblib"
        self.calibrator_bundle = joblib.load(cal_path) if cal_path.is_file() else None

    def _resolve_transformed_feature_names(self) -> List[str]:
        """Résout l'ordre exact des colonnes produites par le ColumnTransformer."""
        if self.preprocessor is None or not hasattr(self.preprocessor, "transformers_"):
            return list(self.feature_names)
        names: List[str] = []
        for name, trans, cols in self.preprocessor.transformers_:
            if trans == "drop" or name == "remainder":
                continue
            if hasattr(trans, "get_feature_names_out"):
                try:
                    names.extend([str(c) for c in trans.get_feature_names_out(cols)])
                    continue
                except Exception:
                    pass
            names.extend([str(c) for c in cols])
        return names if names else list(self.feature_names)

    def _extract_features_df(
        self, url: str, allow_missing_fallback: bool = True
    ) -> pd.DataFrame:
        """Valide l'URL et extrait les descripteurs sous forme de DataFrame ordonné."""
        exp_for_val = "D" if self.experiment in ("D", "HOST_ONLY") else self.experiment
        _validate_url(url, experiment=exp_for_val)
        parsed = urlparse(url)
        if parsed.scheme and parsed.scheme.lower() not in ("http", "https"):
            raise InvalidURLError(
                f"Schéma '{parsed.scheme}' non supporté (seuls http et https sont acceptés)."
            )
        if self.experiment in ("D", "HOST_ONLY"):
            feats = host_features(url)
        else:
            feats = compute_url_features(url)

        row: Dict[str, float] = {}
        fallback_used: List[str] = []
        for f in self.feature_names:
            v = feats.get(f)
            if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
                if not allow_missing_fallback:
                    raise ValueError(f"Descripteur '{f}' manquant ou non fini pour l'URL {url!r}.")
                fallback_used.append(f)
                row[f] = 0.0
            else:
                try:
                    fv = float(v)
                    if not np.isfinite(fv):
                        raise ValueError(f"Valeur non finie pour {f}: {v}")
                    row[f] = fv
                except (ValueError, TypeError) as exc:
                    if not allow_missing_fallback:
                        raise ValueError(f"Descripteur '{f}' invalide : {v}") from exc
                    fallback_used.append(f)
                    row[f] = 0.0
        if fallback_used:
            log.warning(
                "Repli explicite à 0.0 pour les descripteurs manquants/invalides %s sur %s",
                fallback_used,
                url,
            )
        self._last_fallback_features = fallback_used
        return pd.DataFrame([row])[self.feature_names]

    def _extract_phi_vector(self, X_trans: np.ndarray) -> np.ndarray:
        """Normalise la sortie de TreeExplainer.shap_values() pour la classe 1 (Phishing)."""
        raw_shap = self.explainer.shap_values(X_trans)
        if isinstance(raw_shap, list):
            arr = np.asarray(raw_shap[1 if len(raw_shap) > 1 else 0], dtype=float)
            phi = arr[0] if arr.ndim > 1 else arr
        elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3:
            cls_idx = 1 if raw_shap.shape[2] > 1 else 0
            phi = raw_shap[0, :, cls_idx]
        elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 2:
            phi = raw_shap[0]
        else:
            phi = np.asarray(raw_shap, dtype=float).ravel()
        return np.asarray(phi, dtype=float)

    def _compute_calibrated_risk(self, raw_proba: float) -> Optional[float]:
        if self.calibrator_bundle is None:
            return None
        iso = self.calibrator_bundle.get("isotonic")
        if iso is None:
            return None
        return float(np.clip(iso.predict([raw_proba])[0], 0.0, 1.0))

    @staticmethod
    def _risk_level(score: float) -> str:
        if score >= 0.85:
            return "Critique"
        if score >= 0.50:
            return "Élevé"
        if score >= 0.20:
            return "Modéré"
        return "Faible"

    def explain(self, url: str) -> Dict[str, Any]:
        """Calcule les valeurs SHAP pour une URL et vérifie l'additivité locale."""
        t0 = time.perf_counter()
        df_raw = self._extract_features_df(url)
        fallback_used = list(getattr(self, "_last_fallback_features", []))

        X_trans = self.preprocessor.transform(df_raw) if self.preprocessor is not None else df_raw.values
        proba_phishing = float(self.pipeline.predict_proba(df_raw)[0, 1])
        phi_values_trans = self._extract_phi_vector(X_trans)

        if len(phi_values_trans) != len(self.transformed_feature_names):
            raise RuntimeError(
                f"Désalignement dimensionnel SHAP : {len(phi_values_trans)} valeurs vs "
                f"{len(self.transformed_feature_names)} colonnes transformées."
            )

        # Mapping exact depuis l'ordre transformé vers l'ordre métier self.feature_names
        phi_by_name: Dict[str, float] = {
            name: float(phi) for name, phi in zip(self.transformed_feature_names, phi_values_trans)
        }

        if not np.all(np.isfinite(list(phi_by_name.values()))):
            raise RuntimeError("Valeurs SHAP non finies détectées lors du calcul.")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        shap_sum = float(sum(phi_by_name.values()))
        reconstructed_raw = self.base_value + shap_sum
        if self.shap_space == "log_odds":
            reconstructed_proba = float(1.0 / (1.0 + np.exp(-np.clip(reconstructed_raw, -50.0, 50.0))))
        else:
            reconstructed_proba = reconstructed_raw
        additivity_error = abs(proba_phishing - reconstructed_proba)

        contributions: Dict[str, float] = {}
        top_phishing: List[Dict[str, Any]] = []
        top_legitimate: List[Dict[str, Any]] = []

        for name in self.feature_names:
            val_phi = phi_by_name[name]
            val_raw = float(df_raw[name].iloc[0])
            contributions[name] = val_phi

            entry = {
                "feature": name,
                "description": FEATURE_DESCRIPTIONS.get(name, name),
                "value": val_raw,
                "shap_value": round(val_phi, 6),
                "interpretation": _build_factor_interpretation(name, val_raw, val_phi),
            }
            if val_phi > 1e-4:
                top_phishing.append(entry)
            elif val_phi < -1e-4:
                top_legitimate.append(entry)

        top_phishing.sort(key=lambda x: x["shap_value"], reverse=True)
        top_legitimate.sort(key=lambda x: x["shap_value"])

        calibrated_risk = self._compute_calibrated_risk(proba_phishing)
        verdict = "phishing" if proba_phishing >= 0.5 else "legitime"
        risk_ref = calibrated_risk if calibrated_risk is not None else proba_phishing

        top_drivers = sorted(
            [(k, v) for k, v in contributions.items()],
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )[:3]
        driver_phrases = [
            f"{k}={_format_feature_value(float(df_raw[k].iloc[0]))} ({v:+.3f})"
            for k, v in top_drivers
        ]
        human_summary = (
            f"Verdict {verdict.upper()} (score brut {proba_phishing:.4f}, "
            f"niveau de risque {self._risk_level(risk_ref)}). "
            f"Facteurs dominants : {', '.join(driver_phrases)}."
        )

        return {
            "success": True,
            "url": url,
            "experiment": self.experiment,
            "model_name": type(self.classifier).__name__,
            "model_type": self.model_type,
            "shap_space": self.shap_space,
            "predicted_class": 1 if proba_phishing >= 0.5 else 0,
            "predicted_proba": round(proba_phishing, 4),
            "raw_model_score": round(proba_phishing, 6),
            "calibrated_risk": round(calibrated_risk, 6) if calibrated_risk is not None else None,
            "risk_level": self._risk_level(risk_ref),
            "verdict": verdict,
            "base_value": round(self.base_value, 4),
            "shap_sum": round(shap_sum, 4),
            "reconstructed_proba": round(reconstructed_proba, 4),
            "additivity_error": float(additivity_error),
            "additivity_valid": bool(additivity_error < 1e-4),
            "latency_ms": round(latency_ms, 2),
            "feature_order_verified": True,
            "fallback_features_used": fallback_used,
            "human_summary": human_summary,
            "contributions": contributions,
            "top_phishing_factors": top_phishing,
            "top_legitimate_factors": top_legitimate,
        }

    def generate_waterfall_plot_base64(self, url: str, max_display: int = 10) -> str:
        """
        Génère un véritable graphique Waterfall SHAP cumulatif (de E[f(x)] vers f(x))
        encodé en base64 pour intégration directe dans l'interface web.
        """
        exp_res = self.explain(url)
        df_raw = self._extract_features_df(url)
        contribs = exp_res["contributions"]

        ordered = sorted(contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)
        top_items = ordered[:max_display]
        tail_items = ordered[max_display:]

        items_bottom_to_top: List[tuple[str, float]] = []
        if tail_items:
            tail_sum = float(sum(v for _, v in tail_items))
            items_bottom_to_top.append((f"Autres ({len(tail_items)} var.)", tail_sum))
        for feat, phi in reversed(top_items):
            val = float(df_raw[feat].iloc[0])
            items_bottom_to_top.append((f"{feat} = {_format_feature_value(val)}", float(phi)))

        labels = [lbl for lbl, _ in items_bottom_to_top]
        deltas = [d for _, d in items_bottom_to_top]

        base_val = float(exp_res["base_value"])
        starts: List[float] = []
        ends: List[float] = []
        cur = base_val
        for d in deltas:
            starts.append(cur)
            cur = cur + d
            ends.append(cur)

        fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=115)
        fig.patch.set_facecolor("#0b0f19")
        ax.set_facecolor("#111827")

        y_pos = np.arange(len(labels))
        for i, (start, end, delta) in enumerate(zip(starts, ends, deltas)):
            left = min(start, end)
            width = max(abs(delta), 0.002)
            color = "#ef4444" if delta > 0 else ("#10b981" if delta < 0 else "#64748b")
            ax.barh(i, width, left=left, height=0.58, color=color, edgecolor="#0f172a", linewidth=0.8)
            if i < len(labels) - 1:
                ax.plot([end, end], [i + 0.29, i + 0.71], color="#94a3b8", linestyle=":", linewidth=0.9)
            text_x = max(start, end) + 0.012 if delta >= 0 else min(start, end) - 0.012
            ha = "left" if delta >= 0 else "right"
            ax.text(
                text_x,
                i,
                f"{delta:+.3f}",
                va="center",
                ha=ha,
                color="#f9fafb",
                fontsize=8.5,
                fontweight="bold",
            )

        ax.axvline(base_val, color="#38bdf8", linestyle="--", linewidth=1.1, label=f"Base E[f(x)] = {base_val:.3f}")
        target_line = (exp_res["base_value"] + exp_res["shap_sum"]) if self.shap_space == "log_odds" else exp_res["predicted_proba"]
        lbl_pred = f"Logit f(x) = {target_line:.3f}" if self.shap_space == "log_odds" else f"Prédiction f(x) = {exp_res['predicted_proba']:.3f}"
        ax.axvline(target_line, color="#f59e0b", linestyle="-", linewidth=1.3, label=lbl_pred)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, color="#e5e7eb", fontsize=9, fontweight="bold")
        if self.shap_space == "log_odds":
            all_x = starts + ends + [base_val, target_line]
            span = max(max(all_x) - min(all_x), 1.0)
            ax.set_xlim(min(all_x) - 0.15 * span, max(all_x) + 0.18 * span)
            ax.set_xlabel("Contribution cumulative en log-odds (TreeSHAP HistGB)", color="#9ca3af", fontsize=9.5)
        else:
            ax.set_xlim(-0.08, 1.12)
            ax.set_xlabel("Contribution cumulative vers P(Phishing)", color="#9ca3af", fontsize=9.5)
        ax.tick_params(colors="#9ca3af")
        ax.grid(axis="x", color="#1f2937", linestyle=":")
        ax.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e5e7eb", fontsize=8.5)

        verdict_color = "#ef4444" if exp_res["verdict"] == "phishing" else "#10b981"
        ax.set_title(
            f"Waterfall TreeSHAP (Exp. {self.experiment}) — {exp_res['verdict'].upper()} (f(x) = {exp_res['predicted_proba']:.4f})\n"
            f"E[f(x)] = {exp_res['base_value']:.4f}  |  Σφᵢ = {exp_res['shap_sum']:+.4f}  |  Erreur additivité = {exp_res['additivity_error']:.1e}",
            color=verdict_color,
            fontsize=10.5,
            pad=10,
            fontweight="bold",
        )

        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        return "data:image/png;base64," + base64.b64encode(buf.read()).decode("utf-8")

    def explain_global_df(self, df_features: pd.DataFrame, max_samples: int = 500) -> pd.DataFrame:
        """Calcule l'importance globale TreeSHAP (mean |phi_i| et moyenne signée) sur un échantillon."""
        df_sub = df_features[self.feature_names].iloc[:max_samples]
        X_trans = self.preprocessor.transform(df_sub) if self.preprocessor is not None else df_sub.values
        raw_shap = self.explainer.shap_values(X_trans)
        if isinstance(raw_shap, list):
            mat = np.asarray(raw_shap[1 if len(raw_shap) > 1 else 0], dtype=float)
        elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3:
            mat = np.asarray(raw_shap[:, :, 1 if raw_shap.shape[2] > 1 else 0], dtype=float)
        else:
            mat = np.asarray(raw_shap, dtype=float)

        rows = []
        for idx, name in enumerate(self.transformed_feature_names):
            col_phi = mat[:, idx]
            rows.append({
                "feature": name,
                "description": FEATURE_DESCRIPTIONS.get(name, name),
                "mean_abs_shap": float(np.mean(np.abs(col_phi))),
                "mean_signed_shap": float(np.mean(col_phi)),
                "std_shap": float(np.std(col_phi)),
                "n_samples": len(df_sub),
            })
        return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def compute_and_save_global_shap(
    sample_size: int = 500,
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = Path("reports/figures"),
) -> Dict[str, pd.DataFrame]:
    """Calcule et sauvegarde l'importance globale TreeSHAP sur le jeu de test pour C et D."""
    from src.config import HOST_FEATURES_CSV, RANDOM_STATE, URL_FEATURES_CSV
    from src.split import make_train_test_split

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, pd.DataFrame] = {}

    for exp, csv_path in [("C", URL_FEATURES_CSV), ("D", HOST_FEATURES_CSV)]:
        if not csv_path.is_file():
            continue
        df = pd.read_csv(csv_path)
        _, df_test = make_train_test_split(df)
        df_sample = df_test.sample(n=min(sample_size, len(df_test)), random_state=RANDOM_STATE)
        explainer = get_explainer(exp)
        df_imp = explainer.explain_global_df(df_sample, max_samples=sample_size)
        df_imp.to_csv(tables_dir / f"shap_global_importance_{exp}.csv", index=False)
        results[exp] = df_imp

    if results:
        fig, axes = plt.subplots(1, len(results), figsize=(7 * len(results), 5.5), dpi=180)
        if len(results) == 1:
            axes = [axes]
        for ax, (exp, df_imp) in zip(axes, results.items()):
            top = df_imp.head(12).iloc[::-1]
            ax.barh(top["feature"], top["mean_abs_shap"], color="#6366f1", edgecolor="#312e81")
            for i, v in enumerate(top["mean_abs_shap"]):
                ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=8.5, fontweight="bold")
            ax.set_xlim(0, top["mean_abs_shap"].max() * 1.22)
            ax.set_xlabel("Importance globale moyenne |φᵢ| (TreeSHAP)")
            ax.set_title(f"Importance globale SHAP — Expérience {exp} (n={int(top['n_samples'].iloc[0])})", fontweight="bold")
        plt.tight_layout()
        plt.savefig(figures_dir / "shap_global_importance_C_D.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    return results


# ── Cache singleton en mémoire ────────────────────────────────────────────────
_EXPLAINERS: Dict[tuple[str, str], PhishExplainer] = {}


def get_explainer(experiment: str = "C", model_type: str = "random_forest") -> PhishExplainer:
    """Retourne l'instance de PhishExplainer mise en cache pour l'expérience et le modèle donnés."""
    global _EXPLAINERS
    norm_m = "hist_gradient_boosting" if str(model_type or "").lower() in ("hgb", "hist_gradient_boosting", "histgradientboosting") else "random_forest"
    key = (str(experiment), norm_m)
    if key not in _EXPLAINERS:
        _EXPLAINERS[key] = PhishExplainer(experiment=experiment, model_type=norm_m)
    return _EXPLAINERS[key]


def explain_url(url: str, experiment: str = "C", model_type: str = "random_forest") -> Dict[str, Any]:
    """Point d'entrée utilitaire rapide pour expliquer une URL."""
    return get_explainer(experiment=experiment, model_type=model_type).explain(url)
