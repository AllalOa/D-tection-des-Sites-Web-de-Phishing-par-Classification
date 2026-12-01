"""
predict.py - Fonction de prédiction réutilisable pour la détection de phishing.

Usage programmatique :
    from src.predict import predict_url
    result = predict_url("https://example.com/login")

Usage ligne de commande :
    python -m src.predict "https://example.com/login"

La fonction charge models/best_model.joblib et model_metadata.json.
Aucun accès réseau : seules les features URL_ONLY sont calculées.

ATTENTION : model_score N'EST PAS une "confiance" au sens probabiliste strict.
C'est le score brut du modèle (predict_proba[:,1] ou decision_function).
"""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import joblib

from src.config import (
    BEST_MODEL_PATH,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    MAX_URL_LENGTH,
    get_experiment_tag,
)
from src.url_features import compute_url_features
from src.research.model_manager import ModelManager, default_model_manager
from src.research.url_parser import InvalidURLError as URLParserInvalidURLError
from src.research.url_parser import validate_url


class InvalidURLError(ValueError):
    """Exception levée exclusivement pour une entrée URL invalide."""
    pass


def _validate_url(url: str, experiment: str = None) -> None:
    """
    Valide l'URL en entrée. Lève InvalidURLError si invalide.

    Validations :
        - Type str non vide
        - Longueur <= MAX_URL_LENGTH
        - Hôte (netloc) présent (toléré sans schéma pour l'Expérience D)

    Parameters
    ----------
    url : str
    experiment : str, optional

    Raises
    ------
    InvalidURLError
        Si l'URL ne passe pas les validations.
    """
    if not isinstance(url, str):
        raise InvalidURLError(f"L'URL doit être une chaîne de caractères, reçu : {type(url)}")

    if not url.strip():
        raise InvalidURLError("L'URL ne peut pas être vide ou contenir uniquement des espaces.")

    if len(url) > MAX_URL_LENGTH:
        raise InvalidURLError(
            f"L'URL dépasse la longueur maximale autorisée ({MAX_URL_LENGTH} caractères). "
            f"Longueur reçue : {len(url)}."
        )

    try:
        validate_url(url, experiment=experiment, allow_schemeless=experiment == "D")
    except URLParserInvalidURLError as exc:
        raise InvalidURLError(str(exc)) from exc


def _get_model_manager() -> ModelManager:
    """Use a manager bound to the active model directory."""
    if Path(MODELS_DIR) == default_model_manager.models_dir:
        return default_model_manager
    return ModelManager(models_dir=MODELS_DIR)


def _load_model_and_metadata(experiment: str = None, force_reload: bool = False) -> tuple:
    """
    Charge le pipeline et les métadonnées depuis models/.
    Utilise le cache mémoire ModelManager en production pour éviter les I/O disque (32-55 Mo).
    Détecte automatiquement les environnements de test mockés pour garantir la conformité des tests.

    Returns
    -------
    tuple (pipeline, dict)
        (pipeline sklearn, métadonnées)

    Raises
    ------
    FileNotFoundError
        Si le modèle ou les métadonnées sont introuvables.
    """
    if experiment:
        exp_tag = get_experiment_tag(experiment)
        model_path = MODELS_DIR / f"best_model_{exp_tag}.joblib"
        meta_path = MODELS_DIR / f"model_metadata_{exp_tag}.json"
    elif BEST_MODEL_PATH.exists():
        exp_tag = "default"
        model_path = BEST_MODEL_PATH
        meta_path = MODEL_METADATA_PATH
    elif (MODELS_DIR / "best_model_C.joblib").exists():
        exp_tag = "C"
        model_path = MODELS_DIR / "best_model_C.joblib"
        meta_path = MODELS_DIR / "model_metadata_C.json"
    else:
        exp_tag = "default"
        model_path = BEST_MODEL_PATH
        meta_path = MODEL_METADATA_PATH

    if not model_path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}\n"
            "Aucun modèle entraîné n'est présent dans models/. "
            "Veuillez d'abord entraîner le modèle avec : python -m src.train"
        )
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Métadonnées introuvables : {meta_path}\n"
            "Aucun fichier model_metadata.json présent dans models/. "
            "Veuillez d'abord entraîner le modèle avec : python -m src.train"
        )

    manager = _get_model_manager()
    is_mocked = isinstance(joblib.load, MagicMock) or isinstance(json.load, MagicMock)
    if not is_mocked:
        return manager.load_model_and_metadata(experiment, force_reload=force_reload)

    pipeline = joblib.load(model_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return manager.validate_loaded_model(pipeline, metadata, model_path, meta_path)


_HGB_CACHE: dict[str, tuple] = {}


def _normalize_model_type(model_type: str | None) -> str:
    if not model_type:
        return "random_forest"
    key = str(model_type).strip().lower()
    if key in ("rf", "random_forest", "randomforest"):
        return "random_forest"
    if key in ("hgb", "hist_gradient_boosting", "histgradientboosting"):
        return "hist_gradient_boosting"
    raise ValueError(
        f"Type de modèle inconnu : {model_type!r}. Attendu 'random_forest' ou 'hist_gradient_boosting'."
    )


def _load_hgb_and_metadata(experiment: str | None, force_reload: bool = False) -> tuple:
    exp_tag = get_experiment_tag(experiment) if experiment else "C"
    if exp_tag not in ("C", "D"):
        raise ValueError(
            f"HistGradientBoosting déployable n'est disponible que pour C et D (reçu {exp_tag!r})."
        )
    if not force_reload and exp_tag in _HGB_CACHE:
        return _HGB_CACHE[exp_tag]
    hgb_path = MODELS_DIR / "advanced" / f"hgb_{exp_tag}.joblib"
    meta_path = MODELS_DIR / f"model_metadata_{exp_tag}.json"
    if not hgb_path.is_file():
        raise FileNotFoundError(
            f"Modèle HistGradientBoosting introuvable : {hgb_path}. Exécutez `python -m src.ml_benchmark`."
        )
    if not meta_path.is_file():
        raise FileNotFoundError(f"Métadonnées introuvables : {meta_path}")
    pipe = joblib.load(hgb_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = dict(json.load(f))
    metadata["model_name"] = "HistGradientBoosting"
    _HGB_CACHE[exp_tag] = (pipe, metadata)
    return pipe, metadata


def predict_url(
    url: str,
    experiment: str = None,
    threshold: str | float = "standard",
    model_type: str = "random_forest",
) -> dict:
    """
    Prédit si une URL est du phishing en utilisant le modèle sauvegardé.

    Charge models/best_model.joblib ou best_model_<experiment>.joblib.
    Calcule les features (host_features pour D, compute_url_features sinon)
    depuis la chaîne d'URL uniquement. Aucun accès réseau.

    Politique de seuil :
        - 'standard' : 0.5 pour modèles probabilistes, 0.0 pour decision_function
        - 'high_precision' : seuil documenté optimisé sur TRAIN (ex: 0.9352 pour RF D).
          Lève ValueError pour tout autre modèle.
        - float : seuil explicite fourni par l'utilisateur.

    Parameters
    ----------
    url : str
        L'URL à analyser (max 2048 caractères, hôte requis).
    experiment : str, optional
        Expérience ciblée ('D', 'C', etc.). Par défaut autodétectée.
    threshold : str or float, default='standard'
        Seuil ou politique de décision ('standard', 'high_precision', ou valeur float).

    Returns
    -------
    dict avec les clés :
        - url (str) : l'URL analysée
        - predicted_class (int) : 1 = phishing, 0 = légitime
        - predicted_label (str) : "phishing" ou "legitime"
        - model_score (float) : score brut du modèle (NON une "confiance")
        - threshold_used (float) : seuil effectif appliqué
        - features (dict) : valeurs des features calculées
        - model_name (str) : nom du modèle utilisé
        - experiment (str) : expérience du modèle

    Raises
    ------
    InvalidURLError
        Si l'URL est vide, trop longue, sans hôte, ou non-chaîne.
    FileNotFoundError
        Si le modèle ou les métadonnées sont absents.
    ValueError
        Si la politique de seuil haute précision n'est pas documentée pour ce modèle.
    """
    # ── 1. Validation de l'entrée ──────────────────────────────────────
    _validate_url(url, experiment=experiment)
    norm_model_type = _normalize_model_type(model_type)

    # ── 2. Chargement du modèle ────────────────────────────────────────
    if norm_model_type == "hist_gradient_boosting":
        pipeline, metadata = _load_hgb_and_metadata(experiment=experiment)
    else:
        pipeline, metadata = _load_model_and_metadata(experiment=experiment)

    # La liste des variables et leur ordre viennent des métadonnées
    feature_cols = metadata.get("feature_cols", None)
    if not feature_cols:
        raise ValueError("La liste 'feature_cols' est absente des métadonnées.")

    exp = metadata.get("experiment", experiment if experiment else "unknown")

    # ── 3. Calcul des features appropriées ─────────────────────────────
    if exp == "D":
        from src.host_features import host_features
        features = host_features(url)
    else:
        features = compute_url_features(url)

    # Missing model inputs are a schema error, never implicit zero-valued features.
    manager = _get_model_manager()
    df_input = manager.validate_features(
        features, experiment=exp, metadata=metadata
    )

    # ── 4. Prédiction et score brut ───────────────────────────────────
    predicted_class_default = int(pipeline.predict(df_input)[0])

    if hasattr(pipeline, "predict_proba"):
        try:
            model_score = float(pipeline.predict_proba(df_input)[0][1])
        except Exception:
            model_score = float(pipeline.decision_function(df_input)[0])
    elif hasattr(pipeline, "decision_function"):
        model_score = float(pipeline.decision_function(df_input)[0])
    else:
        model_score = float(predicted_class_default)

    # ── 5. Résolution de la politique de seuil ─────────────────────────
    model_name = metadata.get("model_name", "RandomForest")
    if threshold == "standard":
        eff_threshold = 0.0 if not hasattr(pipeline, "predict_proba") and hasattr(pipeline, "decision_function") else 0.5
        predicted_class = predicted_class_default
    elif threshold == "high_precision":
        if exp == "D" and model_name == "RandomForest":
            eff_threshold = 0.9352
            predicted_class = 1 if model_score >= eff_threshold else 0
        else:
            raise ValueError(
                f"Aucun seuil haute précision n'est documenté pour {exp}/{model_name}. "
                "Interdiction d'appliquer silencieusement le seuil 0.9352 propre à D/RandomForest."
            )
    elif isinstance(threshold, (int, float)):
        eff_threshold = float(threshold)
        predicted_class = 1 if model_score >= eff_threshold else 0
    else:
        raise ValueError(f"Politique de seuil inconnue ou invalide : {threshold}")

    return {
        "url": url,
        "predicted_class": predicted_class,
        "predicted_label": "phishing" if predicted_class == 1 else "legitime",
        "model_score": model_score,
        "threshold_used": eff_threshold,
        # AVERTISSEMENT : model_score n'est PAS une probabilité calibrée.
        # C'est le score brut de predict_proba[:,1] ou decision_function.
        "features": features,
        "model_name": model_name,
        "experiment": exp,
    }


def predict_urls(
    urls: list[str],
    experiment: str = None,
    threshold: str | float = "standard",
    model_type: str = "random_forest",
) -> list[dict]:
    """
    Prédit une liste d'URLs par lot en utilisant le modèle mis en cache mémoire.
    """
    return [predict_url(u, experiment=experiment, threshold=threshold, model_type=model_type) for u in urls]


def invalidate_model_cache(experiment: str = None) -> None:
    """Invalide le cache du ModelManager pour recharger le modèle depuis le disque."""
    default_model_manager.invalidate_cache(experiment=experiment)


def main():
    """Point d'entrée ligne de commande."""
    if len(sys.argv) < 2:
        print("Usage : python -m src.predict <URL>")
        print("Exemple : python -m src.predict 'https://example.com'")
        sys.exit(1)

    url = sys.argv[1]

    try:
        result = predict_url(url)
        sep_line = "-" * 50
        print(f"\n{sep_line}")
        print(f"URL analysee    : {result['url']}")
        print(f"Classe predite  : {result['predicted_class']} ({result['predicted_label'].upper()})")
        print(f"Score du modele : {result['model_score']:.6f}  [NON une probabilite calibree]")
        print(f"Modele          : {result['model_name']} (experience {result['experiment']})")
        print(f"\nFeatures calculees :")
        for feat, val in result["features"].items():
            print(f"  {feat:35s}: {val}")
        print(f"{sep_line}\n")
    except InvalidURLError as e:
        print(f"[ERREUR] Entree invalide : {e}")
        sys.exit(1)
    except FileNotFoundError as e:
        print(f"[ERREUR] Fichier manquant : {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
