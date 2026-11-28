"""
Evaluator for advanced models on URL_ONLY feature space (Exp C).
Uniform evaluation with PR-AUC, ROC-AUC, F1, Precision, Recall, confusion matrix,
and rigorous subgroup analysis (G1: https://www., G2: bare hosts under https://www., G1_strict).
Includes cluster bootstrap confidence intervals on Host groups.
"""

from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import urllib.parse
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from scipy.stats import binomtest

GROUP_COL = "Host"
TARGET_COL = "phishing"


def get_subgroup_masks(urls: pd.Series) -> Dict[str, pd.Series]:
    """
    Subgroups:
    - G1: Starts with 'https://www.'
    - G2: G1 AND bare host (path in ('', '/'), no query, no fragment)
    - G1_strict: G1 but NOT G2 (disjoint population)
    """
    def is_g1(u: str) -> bool:
        return str(u).startswith("https://www.")

    def is_g2(u: str) -> bool:
        if not is_g1(u):
            return False
        parsed = urllib.parse.urlsplit(str(u))
        return (parsed.path in ("", "/")) and (not parsed.query) and (not parsed.fragment)

    g1_mask = urls.apply(is_g1)
    g2_mask = urls.apply(is_g2)
    g1_strict_mask = g1_mask & (~g2_mask)

    return {
        "G1": g1_mask,
        "G2": g2_mask,
        "G1_strict": g1_strict_mask,
    }


def cluster_bootstrap_ci(
    df_sub: pd.DataFrame,
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    Computes 95% bootstrap confidence interval by resampling distinct Hosts.
    """
    rng = np.random.RandomState(seed)
    unique_hosts = df_sub[GROUP_COL].unique()
    host_to_indices = df_sub.groupby(GROUP_COL).indices

    pr_aucs = []
    roc_aucs = []

    for _ in range(n_boot):
        sampled_hosts = rng.choice(unique_hosts, size=len(unique_hosts), replace=True)
        idx = np.concatenate([host_to_indices[h] for h in sampled_hosts])
        y_b = y_true[idx]
        s_b = y_score[idx]

        if len(np.unique(y_b)) > 1:
            try:
                pr_aucs.append(average_precision_score(y_b, s_b))
            except Exception:
                pass
            try:
                roc_aucs.append(roc_auc_score(y_b, s_b))
            except Exception:
                pass

    pr_ci = (
        float(np.percentile(pr_aucs, 2.5)) if pr_aucs else np.nan,
        float(np.percentile(pr_aucs, 97.5)) if pr_aucs else np.nan,
    )
    roc_ci = (
        float(np.percentile(roc_aucs, 2.5)) if roc_aucs else np.nan,
        float(np.percentile(roc_aucs, 97.5)) if roc_aucs else np.nan,
    )
    return pr_ci, roc_ci


def evaluate_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Computes standard classification metrics at a given threshold.
    """
    y_pred = (y_score >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    pr_auc = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else np.nan
    roc_auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else np.nan

    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def paired_host_brier_comparison(
    y_true: np.ndarray,
    reference_scores: np.ndarray,
    candidate_scores: np.ndarray,
    hosts: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare two models on paired per-host mean Brier loss.

    The point estimate and percentile confidence interval resample hosts, not
    individual URLs. The two-sided sign test treats each host as one paired
    unit under the null that either model wins equally often. Negative delta
    means the candidate has lower (better) Brier loss than the reference.
    """
    y = np.asarray(y_true)
    reference = np.asarray(reference_scores, dtype=float)
    candidate = np.asarray(candidate_scores, dtype=float)
    groups = np.asarray(hosts)
    if not (len(y) == len(reference) == len(candidate) == len(groups)):
        raise ValueError("Targets, scores et hôtes doivent avoir la même longueur.")
    if len(y) == 0:
        raise ValueError("La comparaison appariée exige au moins une observation.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Les cibles doivent être binaires (0/1).")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("Les scores doivent être finis.")
    if ((reference < 0) | (reference > 1) | (candidate < 0) | (candidate > 1)).any():
        raise ValueError("Les scores Brier doivent être compris entre 0 et 1.")
    if pd.isna(groups).any():
        raise ValueError("Les identifiants d'hôte ne peuvent pas être manquants.")
    if n_boot < 100:
        raise ValueError("n_boot doit être au moins 100 pour estimer un intervalle utile.")

    losses = pd.DataFrame({
        "host": groups,
        "reference": np.square(reference - y),
        "candidate": np.square(candidate - y),
    }).groupby("host", sort=True)[["reference", "candidate"]].mean()
    differences = (losses["candidate"] - losses["reference"]).to_numpy()
    n_hosts = len(differences)
    if n_hosts < 2:
        raise ValueError("La comparaison appariée par hôte exige au moins deux hôtes.")

    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(n_boot, dtype=float)
    batch_size = max(1, min(32, 1_000_000 // n_hosts))
    for start in range(0, n_boot, batch_size):
        stop = min(start + batch_size, n_boot)
        sampled = rng.integers(0, n_hosts, size=(stop - start, n_hosts))
        bootstrap_means[start:stop] = differences[sampled].mean(axis=1)

    nonzero = differences != 0
    wins = int((differences[nonzero] < 0).sum())
    n_nonzero = int(nonzero.sum())
    p_value = (
        float(binomtest(wins, n_nonzero, p=0.5, alternative="two-sided").pvalue)
        if n_nonzero
        else 1.0
    )
    return {
        "n_hosts": int(n_hosts),
        "n_nonzero_host_differences": n_nonzero,
        "mean_candidate_minus_reference_brier": float(differences.mean()),
        "ci_95_lower": float(np.percentile(bootstrap_means, 2.5)),
        "ci_95_upper": float(np.percentile(bootstrap_means, 97.5)),
        "sign_test_p_value": p_value,
        "bootstrap_resamples": int(n_boot),
        "random_state": int(seed),
        "interpretation": "negative favors candidate; internal PhiUSIIL split only",
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm-adjusted p-values in their original order."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("p_values must be a one-dimensional sequence in [0, 1].")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running_max = 0.0
    count = len(p)
    for rank, index in enumerate(order):
        running_max = max(running_max, (count - rank) * p[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted.tolist()
