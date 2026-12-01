"""
services.py — couche « données » de l'application PhishGuard (PROJ-IASD01).

Rôle : séparer la logique (chargement / validation des résultats, règles de
fiabilité des prédictions) de la couche HTTP (app.py), pour pouvoir la tester.

Principe clé : les métriques affichées par l'application proviennent des
artefacts du projet (reports/tables/*.csv). Les valeurs documentées
(Documentation PROJ-IASD01, v1.0, §6) ne servent que de REPLI lorsque le CSV
est absent ou incohérent, et l'interface indique toujours la source utilisée.
"""

from __future__ import annotations

import copy
import logging
import math
import re
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import sys

log = logging.getLogger("phishguard")

def _find_project_root() -> Path:
    """Trouve la racine du projet en remontant depuis __file__."""
    cur = Path(__file__).resolve().parent
    for _ in range(5):
        if (cur / "models").is_dir() and (cur / "src").is_dir() and (cur / "reports").is_dir():
            return cur
        cur = cur.parent
    fallback = Path(__file__).resolve().parent.parent.parent
    if (fallback / "models").is_dir():
        return fallback
    return Path(__file__).resolve().parent.parent

PROJECT_ROOT = _find_project_root()
DEFAULT_TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ══════════════════════════════════════════════════════════════════════════════
#  Constantes du protocole (identiques à la documentation §2.1 et §8.4)
# ══════════════════════════════════════════════════════════════════════════════

TEST_N_PHISHING = 19_826      # phishing dans le jeu de test indépendant
TEST_N_LEGIT = 27_052         # légitimes dans le jeu de test indépendant
TEST_SIZE = TEST_N_PHISHING + TEST_N_LEGIT  # 46 878

EXP_ORDER = ["A", "B", "B_prime", "C", "D"]

#: Expériences dont les variables sont calculables depuis la seule chaîne d'URL.
#: A, B et B′ exigent des variables de page (LineOfCode, HasPasswordField…) que
#: l'application ne peut pas obtenir : leur prédiction interactive serait fausse
#: (variables remplacées par 0 — cf. documentation §8.5).
PREDICTABLE = ("C", "D")
DEFAULT_EXPERIMENT = "C"

#: Seuil « high_precision » : documenté uniquement pour D / RandomForest (§8.4).
HIGH_PRECISION_THRESHOLD = 0.9352
STANDARD_THRESHOLD = 0.5

MAX_URL_LENGTH = 2048
MAX_BATCH_ROWS = 500
MAX_BATCH_UPLOAD_BYTES = 3 * 1024 * 1024

DATASET_INFO = {
    "name": "PhiUSIIL Phishing URL Dataset (UCI id 967)",
    "raw_rows": 235_795,
    "total_rows": 235_370,       # après suppression de 425 doublons exacts
    "duplicates_removed": 425,
    "total_cols": 56,
    "train_size": 188_492,
    "test_size": TEST_SIZE,
    "n_phishing": 100_520,
    "n_legitimate": 134_850,
    "phishing_pct": 42.71,
    "legitimate_pct": 57.29,
    "distinct_hosts": 219_094,
}

# ══════════════════════════════════════════════════════════════════════════════
#  Valeurs documentées (REPLI) — Documentation PROJ-IASD01 §6.1 / §6.3
# ══════════════════════════════════════════════════════════════════════════════

_FALLBACK_EXPERIMENTS = {
    "A": {
        "tag": "A", "name": "Exp. A — Full Features",
        "short": "A (50 vars)", "color": "#4d8dff",
        "n_features": 50, "feature_type": "50 numériques + TLD",
        "description": "Référence complète : toutes les variables URL, page et dérivées",
        "needs_network": True, "best_model": "RandomForest",
        "hyperparams": "max_depth=None, n_estimators=100",
        "metrics": {"pr_auc": 1.0000, "roc_auc": 1.0000,
                    "tp": 19826, "fp": 0, "tn": 27052, "fn": 0},
        "cv_ap": "1.0000 ± 0.0000", "train_time": "356 s",
    },
    "B": {
        "tag": "B", "name": "Exp. B — Sans DERIVED",
        "short": "B (44 vars)", "color": "#8b5cf6",
        "n_features": 44, "feature_type": "44 numériques + TLD",
        "description": "A sans les 6 variables dérivées (URLSimilarityIndex, etc.)",
        "needs_network": True, "best_model": "RandomForest",
        "hyperparams": "max_depth=None, n_estimators=200",
        "metrics": {"pr_auc": 1.0000, "roc_auc": 1.0000,
                    "tp": 19824, "fp": 2, "tn": 27050, "fn": 2},
        "cv_ap": "1.0000 ± 0.0000", "train_time": "558 s",
    },
    "B_prime": {
        "tag": "B_prime", "name": "Exp. B′ — Purified Content",
        "short": "B′ (38 vars)", "color": "#22d3ee",
        "n_features": 38, "feature_type": "38 numériques (sans TLD)",
        "description": "B sans les 6 variables URL non reproductibles ni les dérivées",
        "needs_network": True, "best_model": "RandomForest",
        "hyperparams": "max_depth=20, n_estimators=200",
        "metrics": {"pr_auc": 0.999996, "roc_auc": 0.999997,
                    "tp": 19816, "fp": 13, "tn": 27039, "fn": 10},
        "cv_ap": "0.999994", "train_time": "323 s",
    },
    "C": {
        "tag": "C", "name": "Exp. C — URL-Only (Déployable)",
        "short": "C (18 vars)", "color": "#34e0a1",
        "n_features": 18, "feature_type": "18 URL recalculées",
        "description": "Modèle déployable — variables extraites uniquement de la chaîne URL",
        "needs_network": False, "best_model": "RandomForest",
        "hyperparams": "max_depth=20, n_estimators=200",
        "metrics": {"pr_auc": 0.9979, "roc_auc": 0.9974,
                    "tp": 19637, "fp": 62, "tn": 26990, "fn": 189},
        "cv_ap": "0.9981 ± 0.0002", "train_time": "224 s",
    },
    "D": {
        "tag": "D", "name": "Exp. D — Host-Only",
        "short": "D (10 vars)", "color": "#ff9f43",
        "n_features": 10, "feature_type": "10 variables du nom d'hôte",
        "description": "Variables extraites uniquement du nom d'hôte normalisé",
        "needs_network": False, "best_model": "RandomForest",
        "hyperparams": "max_depth=20, n_estimators=200",
        "metrics": {"pr_auc": 0.8585, "roc_auc": 0.8473,
                    "tp": 12624, "fp": 1649, "tn": 25403, "fn": 7202},
        "cv_ap": "0.8544 ± 0.0069", "train_time": "≈ 210 s",
    },
}

#: Sous-groupes structurels (Documentation §7.3) — repli si le CSV est absent.
SUBGROUPS_DOC = [
    # exp, G1 PR-AUC [IC95], G2 PR-AUC [IC95], G2 FP, G2 FN
    ("A", 1.0000, (1.0000, 1.0000), 1.0000, (1.0000, 1.0000), 0, 0),
    ("B", 0.9999, (1.0000, 1.0000), 0.9999, (0.9998, 1.0000), 2, 0),
    ("B_prime", 0.9983, (0.9951, 0.9999), 0.9998, (0.9992, 1.0000), 13, 0),
    ("C", 0.8426, (0.8069, 0.8724), 0.5521, (0.4823, 0.6213), 62, 86),
    ("D", 0.2727, (0.2231, 0.3302), 0.2254, (0.1624, 0.2958), 1649, 108),
]

#: Répartition des préfixes d'URL par classe (Documentation §7.1, figure 5), en %.
PREFIX_BIAS_DOC = {
    "labels": ["http:// (sans www)", "http://www.", "https:// (sans www)", "https://www."],
    "legitimate": [0.0, 0.0, 0.0, 100.0],
    "phishing": [12.3, 39.1, 46.2, 2.4],
}

#: Références de comparaison pour l'expérience C (Documentation §6.3).
BASELINES_DOC = [
    ("RandomForest (retenu)", 0.9969, 0.9905, 0.9936, 0.9979),
    ("Règle de préfixe https://www.", 1.0000, 0.9763, 0.9880, 0.9863),
    ("DummyClassifier", 0.0, 0.0, 0.0, 0.4229),
]


# ══════════════════════════════════════════════════════════════════════════════
#  Utilitaires génériques
# ══════════════════════════════════════════════════════════════════════════════

def to_jsonable(obj):
    """Convertit récursivement numpy / NaN en types JSON valides."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if np is not None:
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            obj = float(obj)
        if isinstance(obj, np.ndarray):
            return to_jsonable(obj.tolist())
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    return obj


def _num(value):
    """Retourne un float fini ou None."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def read_table(tables_dir: Path, filename: str):
    """Lit un CSV de reports/tables/ ; colonnes en minuscules ; None si absent/illisible."""
    path = Path(tables_dir) / filename
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # fichier corrompu
        log.warning("CSV illisible %s : %s", path, exc)
        return None
    if df.empty:
        return None
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def table_records(tables_dir: Path, filename: str):
    """CSV → liste de dicts JSON-safe (NaN → None), clés en minuscules."""
    df = read_table(tables_dir, filename)
    if df is None:
        return []
    return to_jsonable(df.to_dict("records"))


# ══════════════════════════════════════════════════════════════════════════════
#  Chargement des expériences (CSV d'abord, valeurs documentées en repli)
# ══════════════════════════════════════════════════════════════════════════════

def confusion_metrics(tp, fp, tn, fn):
    """Précision / rappel / F1 recalculés depuis la matrice de confusion."""
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def valid_confusion(tp, fp, tn, fn) -> bool:
    """La matrice doit correspondre exactement au jeu de test du protocole."""
    return (
        all(isinstance(v, int) and v >= 0 for v in (tp, fp, tn, fn))
        and tp + fn == TEST_N_PHISHING
        and tn + fp == TEST_N_LEGIT
    )


def _pick_best_model_row(df: pd.DataFrame, best_model: str):
    """Ligne du meilleur modèle (RandomForest) dans test_metrics_<exp>.csv."""
    if "model" not in df.columns:
        return None
    names = df["model"].astype(str).str.lower().str.replace(r"[\s_\-]", "", regex=True)
    target = best_model.lower().replace(" ", "")
    hit = df[names == target]
    if hit.empty:
        hit = df[names.str.contains(target, regex=False)]
    return None if hit.empty else hit.iloc[0]


def _metrics_from_csv(tables_dir, exp):
    """Métriques de test de l'expérience depuis le CSV ; None si invalide."""
    df = read_table(tables_dir, f"test_metrics_{exp['tag']}.csv")
    if df is None:
        return None
    row = _pick_best_model_row(df, exp["best_model"])
    if row is None:
        return None
    try:
        tp, fp, tn, fn = (int(row[c]) for c in ("tp", "fp", "tn", "fn"))
    except (KeyError, TypeError, ValueError):
        return None
    if not valid_confusion(tp, fp, tn, fn):
        log.warning("test_metrics_%s.csv : matrice de confusion incohérente avec le "
                    "protocole (%s/%s/%s/%s) — repli sur les valeurs documentées.",
                    exp["tag"], tp, fp, tn, fn)
        return None
    metrics = {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
               **confusion_metrics(tp, fp, tn, fn)}
    for key in ("pr_auc", "roc_auc"):
        value = _num(row.get(key)) if key in row.index else None
        metrics[key] = value if value is not None else exp["metrics"][key]
    return metrics


def _cv_ap_from_csv(tables_dir, exp):
    df = read_table(tables_dir, f"cv_results_{exp['tag']}.csv")
    if df is None or "average_precision_mean" not in df.columns:
        return None
    row = _pick_best_model_row(df, exp["best_model"])
    if row is None:
        return None
    mean = _num(row["average_precision_mean"])
    std = _num(row.get("average_precision_std")) if "average_precision_std" in row.index else None
    if mean is None:
        return None
    return f"{mean:.4f} ± {std:.4f}" if std is not None else f"{mean:.4f}"


def load_experiments(tables_dir: Path):
    """
    Retourne (experiments, sources).

    experiments[tag]["metrics"] contient précision / rappel / F1 TOUJOURS
    recalculés depuis la matrice de confusion (cohérence arithmétique).
    sources[tag] ∈ {"csv", "documentation"} indique l'origine des chiffres.
    """
    experiments, sources = {}, {}
    for tag in EXP_ORDER:
        exp = copy.deepcopy(_FALLBACK_EXPERIMENTS[tag])
        csv_metrics = _metrics_from_csv(tables_dir, exp)
        if csv_metrics is not None:
            exp["metrics"] = csv_metrics
            cv_ap = _cv_ap_from_csv(tables_dir, exp)
            if cv_ap:
                exp["cv_ap"] = cv_ap
            sources[tag] = "csv"
        else:
            m = exp["metrics"]
            m.update(confusion_metrics(m["tp"], m["fp"], m["tn"], m["fn"]))
            sources[tag] = "documentation"
        exp["predictable"] = tag in PREDICTABLE
        exp["n_errors"] = exp["metrics"]["fp"] + exp["metrics"]["fn"]
        experiments[tag] = exp
    return experiments, sources


# ══════════════════════════════════════════════════════════════════════════════
#  Fiabilité d'une prédiction (biais du jeu de données — Documentation §7)
# ══════════════════════════════════════════════════════════════════════════════

def url_subgroup(url: str):
    """
    'G2' : https://www. + aucun chemin / requête / fragment (ex. https://www.x.com/)
    'G1' : commence par https://www. (mais possède un chemin, une requête…)
    None : autre.
    Cette définition suit exactement la documentation §7.3 (sensible à la casse).
    """
    if not isinstance(url, str) or not url.startswith("https://www."):
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return "G1"
    if parts.path in ("", "/") and not parts.query and not parts.fragment:
        return "G2"
    return "G1"


def reliability_notes(url: str, experiment: str, experiments=None):
    """Avertissements scientifiques à afficher à côté d'une prédiction."""
    notes = []
    group = url_subgroup(url)
    if experiment == "C" and group == "G2":
        notes.append({
            "level": "warning", "code": "G2",
            "text": ("URL nue de type « https://www.domaine/ » (sous-groupe G2). Dans le jeu de "
                     "test, le modèle C n'y atteint que PR-AUC = 0,55 : la prédiction est peu "
                     "fiable (doc. §7.3)."),
        })
    elif group is not None:
        notes.append({
            "level": "info", "code": "G1",
            "text": ("Le préfixe « https://www. » est présent chez 100 % des URLs légitimes du "
                     "corpus et seulement 2,4 % des phishing : le modèle peut s'appuyer sur ce "
                     "raccourci (doc. §7.1)."),
        })
    if experiment == "D":
        notes.append({
            "level": "warning", "code": "D",
            "text": "Le nom d'hôte seul manque 36,3 % des attaques (rappel 0,64) — usage indicatif.",
        })
    return notes


def classify_label(predicted_class) -> str:
    return "phishing" if int(predicted_class) == 1 else "legitimate"


# ══════════════════════════════════════════════════════════════════════════════
#  Volets requis pour le barème complet (Qualité, EDA, Stats, Benchmark/Lot)
# ══════════════════════════════════════════════════════════════════════════════

def load_quality_control(tables_dir: Path | None = None) -> dict:
    """Charge les données du volet 1 : Contrôle qualité des données."""
    tables_dir = Path(tables_dir) if tables_dir else DEFAULT_TABLES_DIR
    duplicates = {
        "raw_rows": DATASET_INFO["raw_rows"],
        "deduplicated_rows": DATASET_INFO["total_rows"],
        "duplicates_removed": DATASET_INFO["duplicates_removed"],
        "duplicates_pct": round((DATASET_INFO["duplicates_removed"] / DATASET_INFO["raw_rows"]) * 100, 3),
        "unique_hosts": DATASET_INFO["distinct_hosts"],
    }
    
    missing_csv = tables_dir / "phase4_missing_values.csv"
    if missing_csv.exists():
        df_miss = pd.read_csv(missing_csv)
        missing_records = df_miss.to_dict(orient="records")
    else:
        missing_records = [{"colonne": "Toutes colonnes (56)", "valeurs_manquantes": 0, "taux_manquant_%": 0.0}]

    feature_families = [
        {"family": "URL_ONLY", "count": 18, "description": "Descripteurs calculés uniquement depuis la chaîne d'URL brute (URLLength, IsDomainIP, etc.)", "network_free": True},
        {"family": "PAGE / HTML", "count": 26, "description": "Descripteurs du contenu DOM / page web téléchargée (LineOfCode, HasPasswordField, etc.)", "network_free": False},
        {"family": "DERIVED", "count": 6, "description": "Variables calculées ou scores de similarité (URLSimilarityIndex, etc.)", "network_free": False},
        {"family": "METADATA & TARGET", "count": 6, "description": "Identifiants, URL, domaine, hôte, TLD et variable cible binaire", "network_free": True},
    ]

    outliers_summary = table_records(tables_dir, "data_quality_outliers.csv")
    consistency_audit = table_records(tables_dir, "feature_consistency_audit.csv")
    collinearity_pairs = table_records(tables_dir, "feature_collinearity_pairs.csv")
    consistency_counts = {}
    for row in consistency_audit:
        st = row.get("source_status", "AUTRE")
        consistency_counts[st] = consistency_counts.get(st, 0) + 1

    return {
        "dataset_info": DATASET_INFO,
        "duplicates": duplicates,
        "missing_records": missing_records,
        "feature_families": feature_families,
        "outliers_summary": outliers_summary,
        "consistency_audit": consistency_audit,
        "consistency_counts": consistency_counts,
        "collinearity_pairs": collinearity_pairs,
    }


def load_statistical_tests(tables_dir: Path | None = None) -> list[dict]:
    """Charge les données du volet 3 : Tests d'hypothèses statistiques formels."""
    tables_dir = Path(tables_dir) if tables_dir else DEFAULT_TABLES_DIR
    tests_csv = tables_dir / "phase4_hypothesis_tests.csv"
    if not tests_csv.exists():
        tests_csv = tables_dir / "formal_statistical_tests.csv"
    if tests_csv.exists():
        df = pd.read_csv(tests_csv)
        return to_jsonable(df.to_dict(orient="records"))
    return []


def summarize_statistical_tests(tests_list: list[dict]) -> dict:
    """Résumé quantitatif des tests statistiques (corrections FWER/FDR et familles)."""
    total = len(tests_list)
    sig_bonf = sum(
        1 for t in tests_list
        if str(t.get("significant_bonf", "")).lower() in ("true", "oui", "1")
    )
    sig_bh = sum(
        1 for t in tests_list
        if str(t.get("significant_bh_fdr", t.get("significant_005", ""))).lower() in ("true", "oui", "1")
    )
    families: dict[str, int] = {}
    for t in tests_list:
        fam = str(t.get("test_type", "Autre")).split("(")[0].strip()
        families[fam] = families.get(fam, 0) + 1
    return {
        "total": total,
        "significant_bonf": sig_bonf,
        "significant_bh_fdr": sig_bh,
        "families": families,
    }


def load_eda_figures(figures_dir: Path | None = None) -> list[dict]:
    """Retourne la liste commentée des figures EDA, modélisation et SHAP disponibles."""
    figures_dir = Path(figures_dir) if figures_dir else DEFAULT_FIGURES_DIR
    catalog = [
        {
            "filename": "phase4_class_distribution.png",
            "title": "Figure 1 : Équilibre des classes",
            "category": "Univarié",
            "desc": "Proportion des sites Phishing (42,71 %) vs Légitime (57,29 %) dans PhiUSIIL (235 370 URLs dédoublonnées)."
        },
        {
            "filename": "phase4_numerical_distributions.png",
            "title": "Figure 2 : Distributions des descripteurs numériques",
            "category": "Univarié",
            "desc": "Histogrammes et densités montrant la forte asymétrie (skewness) des variables de comptage."
        },
        {
            "filename": "eda_histograms_log1p.png",
            "title": "Figure 2b : Densités log1p comparées (Phishing vs Légitime)",
            "category": "Univarié",
            "desc": "Distributions normalisées par log(1+x) sur les 6 variables clés URL et Page (données réelles)."
        },
        {
            "filename": "phase4_url_length_boxplot.png",
            "title": "Figure 3 : Boxplot comparatif de URLLength et DomainLength",
            "category": "Bivarié",
            "desc": "Comparaison sur les 235 370 URLs réelles (médianes URLLength : 26 légitime vs 34 phishing)."
        },
        {
            "filename": "eda_host_features_comparison.png",
            "title": "Figure 3b : Descripteurs d'hôte (Expérience D)",
            "category": "Bivarié",
            "desc": "Comparaison des 4 caractéristiques les plus discriminantes extraites du seul nom d'hôte."
        },
        {
            "filename": "phase4_top_tlds.png",
            "title": "Figure 4 : Distribution des Top Extensions (TLD)",
            "category": "Catégoriel",
            "desc": "Fréquences et taux de phishing observés pour les TLDs (.com, .org, .net, .app, .uk)."
        },
        {
            "filename": "phase4_correlations_bar.png",
            "title": "Figure 5 : Corrélations avec la cible (Pearson vs Spearman)",
            "category": "Corrélations",
            "desc": "Mise en évidence de la non-linéarité : rangs de Spearman nettement supérieurs aux corrélations linéaires."
        },
        {
            "filename": "phase4_correlation_spearman_top25.png",
            "title": "Figure 6 : Matrice de corrélation de Spearman (Top 25)",
            "category": "Corrélations",
            "desc": "Heatmap de colinéarité entre les 25 descripteurs les plus discriminants."
        },
        {
            "filename": "phase4_chi2_contingency.png",
            "title": "Figure 7 : Tailles d'effet des variables binaires (V de Cramér)",
            "category": "Tests Stats",
            "desc": "Degré d'association des variables binaires avec la cible Phishing calculé via Chi-deux."
        },
        {
            "filename": "phase4_prefix_bias.png",
            "title": "Figure 8 : Biais structurel du protocole (https://www.)",
            "category": "Biais & Limites",
            "desc": "Démontre que 100 % des sites légitimes de PhiUSIIL débutent par https://www., contre 2,4 % des phishing."
        },
        {
            "filename": "phase4_page_features_bias.png",
            "title": "Figure 9 : Biais des variables de page HTML (sites morts / vides)",
            "category": "Biais & Limites",
            "desc": "61,8 % des pages phishing ont LineOfCode <= 20 et 83,5 % ont NoOfImage = 0 (vs 0,0 % et 1,0 % légitimes)."
        },
        {
            "filename": "phase4_url_components_bias.png",
            "title": "Figure 10 : Analyse des composants structurels d'URL",
            "category": "Structure",
            "desc": "Présence de chemin, de paramètres de requête et de fragments par classe."
        },
        {
            "filename": "calibration_curves_C_D.png",
            "title": "Figure 11 : Courbes de calibration OOF (Platt & Isotonique)",
            "category": "Modélisation & SHAP",
            "desc": "Fiabilité probabiliste du champion RandomForest avant et après calibration OOF sur C et D."
        },
        {
            "filename": "roc_pr_comparison_C_D.png",
            "title": "Figure 12 : Comparaison multi-modèles ROC & Precision-Recall (C et D)",
            "category": "Modélisation & SHAP",
            "desc": "Courbes ROC et PR sur le jeu de test indépendant (RandomForest, HistGradientBoosting, ExtraTrees)."
        },
        {
            "filename": "shap_global_importance_C_D.png",
            "title": "Figure 13 : Importance globale TreeSHAP (Exp. C et D)",
            "category": "Modélisation & SHAP",
            "desc": "Contribution moyenne |φᵢ| mesurée par TreeExplainer sur le jeu de test."
        },
        {
            "filename": "bias_robustness_comparison.png",
            "title": "Figure 14 : Ablation, sensibilité syntaxique, G2 et multi-splits PSL",
            "category": "Biais & Limites",
            "desc": "Évaluation quantitative de la dépendance au préfixe https://www., sensibilité au slash final et variabilité sur 5 seeds."
        },
    ]

    result = []
    for item in catalog:
        if (figures_dir / item["filename"]).exists():
            item["exists"] = True
            result.append(item)
    return result


_MODEL_TYPES = {
    "RandomForest": ("Ensemble (Bagging)", "Champion Déployable"),
    "HistGradientBoosting": ("Gradient Boosting (Histogramme)", "GridSearchCV (K=5)"),
    "ExtraTrees": ("Ensemble (Extremely Randomized Trees)", "GridSearchCV (K=5)"),
    "DecisionTree": ("Arbre de décision (CART)", "Baseline Arbre"),
    "LinearSVC": ("SVM Linéaire", "Baseline Linéaire"),
    "SVC_RBF": ("SVM Noyau RBF (Sous-échantillon)", "Noyau Non-Linéaire"),
    "LogisticRegression": ("Régression Logistique (L2)", "Baseline Linéaire"),
    "KNN": ("k-Plus Proches Voisins (Sous-échantillon)", "Baseline Instance"),
    "PrefixRule": ("Règle heuristique (https://www.)", "Règle Naïve Biais"),
    "DummyClassifier": ("Classifieur Majoritaire", "Référence Zéro"),
}


def load_model_benchmarks(tables_dir: Path | None = None, experiment: str = "C") -> list[dict]:
    """
    Charge le benchmark réel multi-modèles depuis test_metrics_<exp>.csv,
    cv_results_<exp>.csv et ml_benchmark_extended_C_D.csv (aucune valeur inventée).
    """
    tables_dir = Path(tables_dir) if tables_dir else DEFAULT_TABLES_DIR
    tag = get_experiment_tag(experiment) if "get_experiment_tag" in globals() else experiment

    df_test = read_table(tables_dir, f"test_metrics_{tag}.csv")
    df_cv = read_table(tables_dir, f"cv_results_{tag}.csv")
    df_ext = read_table(tables_dir, "ml_benchmark_extended_C_D.csv")

    cv_map: dict[str, str] = {}
    time_map: dict[str, float] = {}
    if df_cv is not None and "model" in df_cv.columns:
        for _, r in df_cv.iterrows():
            m = str(r["model"]).strip()
            mean = _num(r.get("average_precision_mean"))
            std = _num(r.get("average_precision_std"))
            if mean is not None:
                cv_map[m] = f"{mean:.4f} ± {std:.4f}" if std is not None else f"{mean:.4f}"
            elif _num(r.get("roc_auc_mean")) is not None:
                cv_map[m] = f"ROC {_num(r.get('roc_auc_mean')):.4f}"
            t_sec = _num(r.get("train_time_sec"))
            if t_sec is not None:
                time_map[m] = round(t_sec, 2)

    ext_map: dict[str, dict] = {}
    extra_rows: list[dict] = []
    if df_ext is not None and "experiment" in df_ext.columns:
        sub_ext = df_ext[df_ext["experiment"].astype(str) == tag]
        for _, r in sub_ext.iterrows():
            raw_name = str(r["model"]).strip()
            if raw_name.startswith("RandomForest"):
                ext_map["RandomForest"] = dict(r)
            else:
                extra_rows.append(dict(r))

    rows: list[dict] = []
    if df_test is not None and "model" in df_test.columns:
        for _, r in df_test.iterrows():
            m = str(r["model"]).strip()
            tp, fp, tn, fn = (int(r[c]) for c in ("tp", "fp", "tn", "fn"))
            total = tp + fp + tn + fn
            acc = (tp + tn) / total if total else 0.0
            cm = confusion_metrics(tp, fp, tn, fn)
            pr_auc = _num(r.get("pr_auc")) or 0.0
            roc_auc = _num(r.get("roc_auc")) or 0.0
            m_type, status = _MODEL_TYPES.get(m, ("Modèle ML", "Évalué"))
            ext_info = ext_map.get(m, {})
            rows.append({
                "model": f"{m} (Exp. {tag})" if m == "RandomForest" else m,
                "raw_model": m,
                "type": m_type,
                "f1": round(cm["f1"], 4),
                "pr_auc": round(pr_auc, 4),
                "roc_auc": round(roc_auc, 4),
                "precision": round(cm["precision"], 4),
                "recall": round(cm["recall"], 4),
                "accuracy": round(acc, 4),
                "fpr": round(fp / (fp + tn), 5) if (fp + tn) else 0.0,
                "fnr": round(fn / (fn + tp), 5) if (fn + tp) else 0.0,
                "brier_score": round(float(ext_info["brier_score"]), 5) if ext_info.get("brier_score") is not None else None,
                "cv_score": cv_map.get(m, "—"),
                "latency_ms": round(float(ext_info["latency_1row_ms"]), 2) if ext_info.get("latency_1row_ms") is not None else "—",
                "train_time_s": time_map.get(m, "—"),
                "status": status,
                "source": "csv",
            })

    for er in extra_rows:
        raw_name = str(er["model"]).strip()
        base_key = raw_name.split(" ")[0]
        m_type, status = _MODEL_TYPES.get(base_key, ("Gradient Boosting / Ensemble", "GridSearchCV (K=5)"))
        cv_ap = _num(er.get("cv_ap_mean"))
        rows.append({
            "model": raw_name,
            "raw_model": raw_name,
            "type": m_type,
            "f1": round(float(er.get("f1", 0.0)), 4),
            "pr_auc": round(float(er.get("pr_auc", 0.0)), 4),
            "roc_auc": round(float(er.get("roc_auc", 0.0)), 4),
            "precision": round(float(er.get("precision", 0.0)), 4),
            "recall": round(float(er.get("recall", 0.0)), 4),
            "accuracy": round(float(er.get("accuracy", 0.0)), 4),
            "fpr": round(float(er.get("fpr", 0.0)), 5),
            "fnr": round(float(er.get("fnr", 0.0)), 5),
            "brier_score": round(float(er["brier_score"]), 5) if _num(er.get("brier_score")) is not None else None,
            "cv_score": f"{cv_ap:.4f}" if cv_ap is not None else "—",
            "latency_ms": round(float(er["latency_1row_ms"]), 2) if _num(er.get("latency_1row_ms")) is not None else "—",
            "train_time_s": round(float(er["train_time_s"]), 1) if _num(er.get("train_time_s")) is not None else "—",
            "status": status,
            "source": "csv_extended",
        })

    if not rows:
        exp_doc = _FALLBACK_EXPERIMENTS.get(tag, _FALLBACK_EXPERIMENTS["C"])
        m = exp_doc["metrics"]
        cm = confusion_metrics(m["tp"], m["fp"], m["tn"], m["fn"])
        rows.append({
            "model": f"RandomForest (Exp. {tag} — Repli doc)",
            "raw_model": "RandomForest",
            "type": "Ensemble (Bagging)",
            "f1": round(cm["f1"], 4),
            "pr_auc": round(m["pr_auc"], 4),
            "roc_auc": round(m["roc_auc"], 4),
            "precision": round(cm["precision"], 4),
            "recall": round(cm["recall"], 4),
            "accuracy": round((m["tp"] + m["tn"]) / TEST_SIZE, 4),
            "brier_score": None,
            "cv_score": exp_doc["cv_ap"],
            "latency_ms": "—",
            "status": "Champion Déployable",
            "source": "documentation",
        })

    rows.sort(key=lambda x: (x["pr_auc"], x["f1"]), reverse=True)
    return to_jsonable(rows)


def process_batch_inference_csv(
    df_in: pd.DataFrame,
    experiment: str = "C",
    max_rows: int = MAX_BATCH_ROWS,
    model_type: str = "random_forest",
) -> dict:
    """Traite un fichier CSV d'URLs pour le volet Inférence par lot."""
    if max_rows < 1:
        raise ValueError("La limite de lignes doit être positive.")
    if len(df_in) > max_rows:
        raise ValueError(
            f"Le fichier contient {len(df_in)} lignes ; le maximum autorisé est de {max_rows}."
        )

    from src.predict import InvalidURLError, predict_url
    
    # Détection automatique de la colonne contenant les URLs
    candidates = ["url", "URL", "link", "site", "webpage", "domain"]
    target_col = None
    for c in df_in.columns:
        if c in candidates or "url" in str(c).lower():
            target_col = c
            break
    if not target_col:
        # Prendre la première colonne de type chaîne
        str_cols = df_in.select_dtypes(include=["object"]).columns
        if len(str_cols) > 0:
            target_col = str_cols[0]
        else:
            target_col = df_in.columns[0]

    urls_to_process = df_in[target_col].dropna().astype(str).tolist()[:max_rows]
    records = []
    n_phishing = 0
    n_legit = 0

    import inspect
    _pred_params = inspect.signature(predict_url).parameters
    for url in urls_to_process:
        try:
            kw = {"experiment": experiment}
            if "model_type" in _pred_params:
                kw["model_type"] = model_type
            res = predict_url(url, **kw)
            is_phish = res.get("predicted_class", 0) == 1
            if is_phish:
                n_phishing += 1
            else:
                n_legit += 1
            records.append({
                "url": url,
                "experiment": experiment,
                "verdict": "PHISHING" if is_phish else "LEGITIME",
                "score": round(float(res.get("model_score", 0.0)), 4),
                "is_phishing": is_phish,
                "subgroup": url_subgroup(url) or "—",
                "warnings": ", ".join(res.get("warnings", [])) or "Aucun",
            })
        except InvalidURLError:
            records.append({
                "url": url,
                "experiment": experiment,
                "verdict": "ERREUR",
                "score": 0.0,
                "is_phishing": False,
                "subgroup": "—",
                "warnings": "URL invalide.",
            })

    total = len(records)
    return {
        "experiment": experiment,
        "url_column_used": target_col,
        "total_processed": total,
        "n_phishing": n_phishing,
        "n_legit": n_legit,
        "phishing_pct": round((n_phishing / total) * 100, 2) if total > 0 else 0.0,
        "records": records,
    }


def load_calibration_summary(tables_dir: Path | None = None) -> list[dict]:
    """Charge le bilan de calibration OOF (Raw, Platt, Isotonique) pour C et D."""
    tables_dir = Path(tables_dir) if tables_dir else DEFAULT_TABLES_DIR
    return table_records(tables_dir, "calibration_summary_C_D.csv")


def load_threshold_analysis(tables_dir: Path | None = None) -> list[dict]:
    """Charge l'analyse des politiques de seuillage sélectionnées sur OOF (C et D)."""
    tables_dir = Path(tables_dir) if tables_dir else DEFAULT_TABLES_DIR
    return table_records(tables_dir, "threshold_oof_analysis_C_D.csv")


def load_domain_leakage_audit(tables_dir: Path | None = None) -> list[dict]:
    """Charge l'audit de sensibilité de séparation Host vs Domaine Enregistrable (PSL)."""
    tables_dir = Path(tables_dir) if tables_dir else DEFAULT_TABLES_DIR
    return table_records(tables_dir, "domain_leakage_audit.csv")


def load_error_breakdown(tables_dir: Path | None = None) -> list[dict]:
    """Charge la ventilation structurelle des faux positifs et faux négatifs (C et D)."""
    tables_dir = Path(tables_dir) if tables_dir else DEFAULT_TABLES_DIR
    return table_records(tables_dir, "error_breakdown_C_D.csv")


def load_global_shap(experiment: str = "C", tables_dir: Path | None = None) -> list[dict]:
    """Charge l'importance globale TreeSHAP pré-calculée pour C ou D."""
    tables_dir = Path(tables_dir) if tables_dir else DEFAULT_TABLES_DIR
    tag = "D" if str(experiment).upper() == "D" else "C"
    return table_records(tables_dir, f"shap_global_importance_{tag}.csv")


def load_ablation_results(tables_dir: Path | None = None) -> list[dict]:
    """Charge les résultats d'ablation des caractéristiques."""
    return table_records(Path(tables_dir) if tables_dir else DEFAULT_TABLES_DIR, "feature_ablation_results.csv")


def load_url_sensitivity(tables_dir: Path | None = None) -> list[dict]:
    """Charge les résultats des tests synthétiques de sensibilité URL."""
    return table_records(Path(tables_dir) if tables_dir else DEFAULT_TABLES_DIR, "url_sensitivity_results.csv")


def load_g2_detailed(tables_dir: Path | None = None) -> list[dict]:
    """Charge l'évaluation comparative détaillée sur le sous-groupe nu G2."""
    return table_records(Path(tables_dir) if tables_dir else DEFAULT_TABLES_DIR, "subgroup_g2_detailed.csv")


def load_domain_generalization_splits(tables_dir: Path | None = None) -> list[dict]:
    """Charge l'audit multi-splits Host vs RegistrableDomain_PSL (5 seeds)."""
    return table_records(Path(tables_dir) if tables_dir else DEFAULT_TABLES_DIR, "domain_generalization_splits.csv")


def load_calibration_independent(tables_dir: Path | None = None) -> list[dict]:
    """Charge l'évaluation indépendante de calibration OOF holdout vs Test."""
    return table_records(Path(tables_dir) if tables_dir else DEFAULT_TABLES_DIR, "calibration_independent_check.csv")


def load_host_stat_sensitivity(tables_dir: Path | None = None) -> list[dict]:
    """Charge la comparaison statistique corpus complet vs 1 observation par Host."""
    return table_records(Path(tables_dir) if tables_dir else DEFAULT_TABLES_DIR, "statistical_host_sensitivity.csv")


# ══════════════════════════════════════════════════════════════════════════════
#  Explicabilité Locale SHAP (TreeExplainer) — PROJ-IASD01
# ══════════════════════════════════════════════════════════════════════════════

def explain_url_service(url: str, experiment: str = "C", model_type: str = "random_forest") -> dict:
    """
    Fournit l'explicabilité locale SHAP (TreeExplainer) pour une URL.
    Importe src.explain à la demande pour que l'app démarre même si shap manque.
    """
    try:
        from src.explain import get_explainer
    except ImportError as exc:
        raise RuntimeError(f"Module d'explicabilité SHAP indisponible : {exc}") from exc

    explainer = get_explainer(experiment=experiment, model_type=model_type)
    explanation = explainer.explain(url)
    plot_b64 = explainer.generate_waterfall_plot_base64(url)
    explanation["plot_base64"] = plot_b64
    explanation["waterfall_plot_base64"] = plot_b64
    return explanation


