"""
ml_benchmark.py — Optimisation ML, calibration OOF, analyse de fuite par domaine
enregistrable et évaluation complète des métriques (Phase 4).

Préserve intégralement les modèles scellés (models/best_model_*.joblib) et leurs
hashes SHA-256 tout en produisant :
1. Métriques étendues (Accuracy, Balanced Accuracy, FPR, FNR, Brier, ECE, latence, taille)
   pour tous les modèles et protocoles (A, B, B', C, D).
2. Benchmark GridSearchCV (GroupKFold K=5) de modèles classiques complémentaires sur C et D :
   - HistGradientBoostingClassifier (GBDT natif scikit-learn)
   - ExtraTreesClassifier
3. Calibration post-hoc (Platt & Isotonic) ajustée STRICTEMENT sur les probabilités
   out-of-fold (OOF) du jeu d'entraînement, et optimisation des seuils sur OOF uniquement.
4. Audit anti-fuite comparatif : séparation par Host vs Domaine Enregistrable (PSL eTLD+1).
5. Figures comparatives ROC/PR et courbes de calibration.

Usage :
    python -m src.ml_benchmark
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV, cross_val_predict

from src.config import (
    EXPERIMENT_FEATURES,
    FIGURES_DIR,
    GROUP_COL,
    HOST_FEATURES,
    HOST_FEATURES_CSV,
    MODELS_DIR,
    N_FOLDS,
    RANDOM_STATE,
    REPORTS_DIR,
    TABLES_DIR,
    TARGET_COL,
    TEST_SIZE,
    URL_FEATURES_CSV,
    URL_ONLY_FEATURES,
)
from src.data_loader import load_data
from src.preprocessing import build_pipeline
from src.research.psl import get_registrable_domain
from src.split import make_cv_folds, make_train_test_split


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Calcule l'Expected Calibration Error (ECE) sur n_bins intervalles uniformes."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def compute_full_classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
    is_probability: bool = True,
) -> dict[str, Any]:
    """Calcule toutes les métriques binaires requises à partir des scores."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "fpr": fpr,
        "fnr": fnr,
        "brier_score": float(brier_score_loss(y_true, np.clip(y_score, 0.0, 1.0))) if is_probability else np.nan,
        "ece": compute_ece(y_true, y_score) if is_probability else np.nan,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def enrich_existing_test_metrics(tables_dir: Path = TABLES_DIR) -> pd.DataFrame:
    """Ajoute Accuracy, Balanced Accuracy, FPR et FNR aux tables test_metrics_*.csv existantes."""
    rows = []
    for tag in ["A", "B", "B_prime", "C", "D"]:
        path = tables_dir / f"test_metrics_{tag}.csv"
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            tp, fp, tn, fn = int(r["TP"]), int(r["FP"]), int(r["TN"]), int(r["FN"])
            total = tp + fp + tn + fn
            tpr = tp / (tp + fn) if (tp + fn) else 0.0
            tnr = tn / (tn + fp) if (tn + fp) else 0.0
            fpr = fp / (fp + tn) if (fp + tn) else 0.0
            fnr = fn / (fn + tp) if (fn + tp) else 0.0
            acc = (tp + tn) / total if total else 0.0
            bal_acc = 0.5 * (tpr + tnr)
            rows.append({
                "experiment": tag,
                "model": r["model"],
                "threshold": r["threshold"],
                "accuracy": round(acc, 6),
                "balanced_accuracy": round(bal_acc, 6),
                "precision": round(float(r["precision"]), 6),
                "recall": round(float(r["recall"]), 6),
                "f1": round(float(r["f1"]), 6),
                "roc_auc": round(float(r["roc_auc"]), 6),
                "pr_auc": round(float(r["pr_auc"]), 6),
                "fpr": round(fpr, 6),
                "fnr": round(fnr, 6),
                "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(tables_dir / "protocols_extended_metrics.csv", index=False)
    return df_out


def measure_inference_latency(pipe, X_df: pd.DataFrame) -> tuple[float, float]:
    """Mesure la latence médiane sur 1 ligne (ms) et sur batch de 1000 lignes (ms)."""
    one_row = X_df.iloc[[0]]
    batch_1k = X_df.iloc[:1000]
    # Warm-up
    _ = pipe.predict_proba(one_row)
    _ = pipe.predict_proba(batch_1k)

    times_one = []
    for _ in range(15):
        t0 = time.perf_counter()
        _ = pipe.predict_proba(one_row)
        times_one.append((time.perf_counter() - t0) * 1000.0)

    times_batch = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = pipe.predict_proba(batch_1k)
        times_batch.append((time.perf_counter() - t0) * 1000.0)

    return round(float(np.median(times_one)), 3), round(float(np.median(times_batch)), 3)


def fit_oof_calibrators_and_thresholds(
    oof_probs: np.ndarray,
    y_train: np.ndarray,
) -> dict[str, Any]:
    """
    Ajuste Platt Scaling (Sigmoid) et Isotonic Regression strictement sur les scores OOF
    de validation croisée (Train uniquement), et sélectionne les seuils optimaux sur OOF.
    """
    oof_clipped = np.clip(oof_probs, 1e-7, 1.0 - 1e-7)
    logits = np.log(oof_clipped / (1.0 - oof_clipped)).reshape(-1, 1)

    platt = LogisticRegression(C=1.0, solver="lbfgs", random_state=RANDOM_STATE)
    platt.fit(logits, y_train)
    oof_platt = platt.predict_proba(logits)[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(oof_probs, y_train)
    oof_iso = iso.predict(oof_probs)

    grid = np.linspace(0.05, 0.95, 91)
    f1_grid = [f1_score(y_train, (oof_probs >= t).astype(int), zero_division=0) for t in grid]
    opt_f1_thr = float(grid[int(np.argmax(f1_grid))])

    # Seuil haute précision (Precision OOF >= 0.99, rappel maximal)
    hp_thr = None
    best_hp_rec = -1.0
    for t in np.linspace(0.50, 0.99, 100):
        preds = (oof_probs >= t).astype(int)
        if preds.sum() > 0:
            p = precision_score(y_train, preds, zero_division=0)
            r = recall_score(y_train, preds, zero_division=0)
            if p >= 0.99 and r > best_hp_rec:
                best_hp_rec = r
                hp_thr = float(t)

    return {
        "platt": platt,
        "iso": iso,
        "oof_raw": oof_probs,
        "oof_platt": oof_platt,
        "oof_iso": oof_iso,
        "opt_f1_threshold": opt_f1_thr,
        "high_precision_threshold": hp_thr,
    }


def apply_platt(platt: LogisticRegression, probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    return platt.predict_proba(logits)[:, 1]


def run_experiment_c_d_benchmark() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Exécute le benchmark étendu (GridSearchCV + GroupKFold K=5) et la calibration OOF
    pour les expériences déployables C (URL_ONLY) et D (HOST_ONLY).
    """
    cal_dir = MODELS_DIR / "calibrated"
    cal_dir.mkdir(parents=True, exist_ok=True)
    adv_dir = MODELS_DIR / "advanced"
    adv_dir.mkdir(parents=True, exist_ok=True)

    all_bench_rows = []
    cal_rows = []
    thr_rows = []
    curve_data: dict[str, dict[str, Any]] = {}

    specs = [
        ("C", URL_FEATURES_CSV, URL_ONLY_FEATURES),
        ("D", HOST_FEATURES_CSV, HOST_FEATURES),
    ]

    for exp, csv_path, feat_cols in specs:
        print(f"\n[ml_benchmark] === Expérience {exp} ({len(feat_cols)} features) ===")
        df = pd.read_csv(csv_path)
        df_train, df_test = make_train_test_split(df)
        X_train = df_train[feat_cols]
        y_train = df_train[TARGET_COL].to_numpy()
        groups_train = df_train[GROUP_COL].to_numpy()
        X_test = df_test[feat_cols]
        y_test = df_test[TARGET_COL].to_numpy()
        cv = make_cv_folds(df_train)

        curve_data[exp] = {"y_test": y_test, "models": {}, "calibration": {}}

        # 1. Charger le RandomForest champion existant (sans le modifier!)
        rf_path = MODELS_DIR / f"best_model_{exp}.joblib"
        rf_pipe = joblib.load(rf_path)
        rf_meta = json.loads((MODELS_DIR / f"model_metadata_{exp}.json").read_text(encoding="utf-8"))
        rf_params = {
            "n_estimators": rf_meta["best_params"]["n_estimators"],
            "max_depth": rf_meta["best_params"]["max_depth"],
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        rf_oof_pipe = build_pipeline(feat_cols, RandomForestClassifier(**rf_params), use_tld=False, model_name="RandomForest")
        t0 = time.perf_counter()
        rf_oof = cross_val_predict(
            rf_oof_pipe, X_train, y_train, groups=groups_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        oof_time = time.perf_counter() - t0
        rf_test_prob = rf_pipe.predict_proba(X_test)[:, 1]
        lat_1, lat_1k = measure_inference_latency(rf_pipe, X_test)
        size_mb = round(rf_path.stat().st_size / (1024 * 1024), 2)

        m_rf = compute_full_classification_metrics(y_test, rf_test_prob, threshold=0.5, is_probability=True)
        m_rf.update({
            "experiment": exp,
            "model": "RandomForest (Champion)",
            "cv_ap_mean": round(float(rf_meta.get("cv_average_precision", average_precision_score(y_train, rf_oof))), 6),
            "train_time_s": round(oof_time, 2),
            "latency_1row_ms": lat_1,
            "latency_1000rows_ms": lat_1k,
            "model_size_mb": size_mb,
            "best_params": f"n_estimators={rf_params['n_estimators']}, max_depth={rf_params['max_depth']}",
        })
        all_bench_rows.append(m_rf)
        curve_data[exp]["models"]["RandomForest (Champion)"] = rf_test_prob

        # Calibration OOF pour RandomForest Champion
        cal_rf = fit_oof_calibrators_and_thresholds(rf_oof, y_train)
        p_platt_test = apply_platt(cal_rf["platt"], rf_test_prob)
        p_iso_test = cal_rf["iso"].predict(rf_test_prob)
        joblib.dump({"platt": cal_rf["platt"], "isotonic": cal_rf["iso"], "opt_f1_threshold": cal_rf["opt_f1_threshold"]},
                    cal_dir / f"calibrator_{exp}_RandomForest.joblib", compress=3)

        curve_data[exp]["calibration"]["RandomForest"] = {
            "raw": rf_test_prob,
            "platt": p_platt_test,
            "isotonic": p_iso_test,
        }

        for cal_name, oof_s, tst_s in [
            ("Raw", cal_rf["oof_raw"], rf_test_prob),
            ("Platt_Sigmoid", cal_rf["oof_platt"], p_platt_test),
            ("Isotonic", cal_rf["oof_iso"], p_iso_test),
        ]:
            cal_rows.append({
                "experiment": exp,
                "model": "RandomForest",
                "calibration": cal_name,
                "oof_brier": round(float(brier_score_loss(y_train, np.clip(oof_s, 0.0, 1.0))), 6),
                "oof_ece": round(compute_ece(y_train, oof_s), 6),
                "test_brier": round(float(brier_score_loss(y_test, np.clip(tst_s, 0.0, 1.0))), 6),
                "test_ece": round(compute_ece(y_test, tst_s), 6),
                "test_pr_auc": round(float(average_precision_score(y_test, tst_s)), 6),
            })

        # Analyse des seuils sélectionnés sur OOF puis évalués sur Test
        thr_candidates = [("Standard (0.50)", 0.50, rf_test_prob)]
        thr_candidates.append((f"Optimal_F1_OOF ({cal_rf['opt_f1_threshold']:.2f})", cal_rf["opt_f1_threshold"], rf_test_prob))
        if cal_rf["high_precision_threshold"] is not None:
            thr_candidates.append((f"High_Precision_OOF ({cal_rf['high_precision_threshold']:.4f})", cal_rf["high_precision_threshold"], rf_test_prob))
        thr_candidates.append(("Isotonic_Calibrated (0.50)", 0.50, p_iso_test))
        for policy_label, thr_val, scores_tst in thr_candidates:
            tm = compute_full_classification_metrics(y_test, scores_tst, threshold=thr_val, is_probability=True)
            tm["experiment"] = exp
            tm["model"] = "RandomForest"
            tm["policy"] = policy_label
            thr_rows.append(tm)

        # 2. HistGradientBoostingClassifier via GridSearchCV (GroupKFold K=5)
        t0 = time.perf_counter()
        hgb_pipe = build_pipeline(
            feat_cols,
            HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            use_tld=False,
            model_name="HistGradientBoosting",
        )
        hgb_grid = {
            "classifier__max_iter": [150, 300],
            "classifier__max_depth": [8, 12],
            "classifier__learning_rate": [0.05, 0.1],
        }
        gs_hgb = GridSearchCV(
            hgb_pipe, hgb_grid, cv=cv, scoring="average_precision", refit=True, n_jobs=-1
        )
        gs_hgb.fit(X_train, y_train, groups=groups_train)
        hgb_train_time = time.perf_counter() - t0
        best_hgb = gs_hgb.best_estimator_
        hgb_save = adv_dir / f"hgb_{exp}.joblib"
        joblib.dump(best_hgb, hgb_save, compress=3)

        hgb_test_prob = best_hgb.predict_proba(X_test)[:, 1]
        hgb_oof = cross_val_predict(
            best_hgb, X_train, y_train, groups=groups_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        cal_hgb = fit_oof_calibrators_and_thresholds(hgb_oof, y_train)
        p_hgb_platt = apply_platt(cal_hgb["platt"], hgb_test_prob)
        p_hgb_iso = cal_hgb["iso"].predict(hgb_test_prob)
        for cal_name, oof_s, tst_s in [
            ("Raw", cal_hgb["oof_raw"], hgb_test_prob),
            ("Platt_Sigmoid", cal_hgb["oof_platt"], p_hgb_platt),
            ("Isotonic", cal_hgb["oof_iso"], p_hgb_iso),
        ]:
            cal_rows.append({
                "experiment": exp,
                "model": "HistGradientBoosting",
                "calibration": cal_name,
                "oof_brier": round(float(brier_score_loss(y_train, np.clip(oof_s, 0.0, 1.0))), 6),
                "oof_ece": round(compute_ece(y_train, oof_s), 6),
                "test_brier": round(float(brier_score_loss(y_test, np.clip(tst_s, 0.0, 1.0))), 6),
                "test_ece": round(compute_ece(y_test, tst_s), 6),
                "test_pr_auc": round(float(average_precision_score(y_test, tst_s)), 6),
            })

        lat_1_hgb, lat_1k_hgb = measure_inference_latency(best_hgb, X_test)
        m_hgb = compute_full_classification_metrics(y_test, hgb_test_prob, threshold=0.5, is_probability=True)
        m_hgb.update({
            "experiment": exp,
            "model": "HistGradientBoosting (GridSearchCV)",
            "cv_ap_mean": round(float(gs_hgb.best_score_), 6),
            "train_time_s": round(hgb_train_time, 2),
            "latency_1row_ms": lat_1_hgb,
            "latency_1000rows_ms": lat_1k_hgb,
            "model_size_mb": round(hgb_save.stat().st_size / (1024 * 1024), 2),
            "best_params": str(gs_hgb.best_params_),
        })
        all_bench_rows.append(m_hgb)
        curve_data[exp]["models"]["HistGradientBoosting"] = hgb_test_prob
        print(f"  [HGB {exp}] CV AP={gs_hgb.best_score_:.6f} | Test PR-AUC={m_hgb['pr_auc']:.6f} | F1={m_hgb['f1']:.6f} | Brier={m_hgb['brier_score']:.6f}")

        # 3. ExtraTreesClassifier via GridSearchCV (GroupKFold K=5)
        t0 = time.perf_counter()
        et_pipe = build_pipeline(
            feat_cols,
            ExtraTreesClassifier(random_state=RANDOM_STATE, n_jobs=1),
            use_tld=False,
            model_name="ExtraTrees",
        )
        et_grid = {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [15, 20],
        }
        gs_et = GridSearchCV(
            et_pipe, et_grid, cv=cv, scoring="average_precision", refit=True, n_jobs=-1
        )
        gs_et.fit(X_train, y_train, groups=groups_train)
        et_train_time = time.perf_counter() - t0
        best_et = gs_et.best_estimator_

        et_test_prob = best_et.predict_proba(X_test)[:, 1]
        lat_1_et, lat_1k_et = measure_inference_latency(best_et, X_test)
        import io
        buf = io.BytesIO()
        joblib.dump(best_et, buf, compress=3)
        et_size_mb = round(len(buf.getvalue()) / (1024 * 1024), 2)
        m_et = compute_full_classification_metrics(y_test, et_test_prob, threshold=0.5, is_probability=True)
        m_et.update({
            "experiment": exp,
            "model": "ExtraTrees (GridSearchCV)",
            "cv_ap_mean": round(float(gs_et.best_score_), 6),
            "train_time_s": round(et_train_time, 2),
            "latency_1row_ms": lat_1_et,
            "latency_1000rows_ms": lat_1k_et,
            "model_size_mb": et_size_mb,
            "best_params": str(gs_et.best_params_),
        })
        all_bench_rows.append(m_et)
        curve_data[exp]["models"]["ExtraTrees"] = et_test_prob
        print(f"  [ET  {exp}] CV AP={gs_et.best_score_:.6f} | Test PR-AUC={m_et['pr_auc']:.6f} | F1={m_et['f1']:.6f} | Brier={m_et['brier_score']:.6f}")

    df_bench = pd.DataFrame(all_bench_rows)
    df_cal = pd.DataFrame(cal_rows)
    df_thr = pd.DataFrame(thr_rows)

    df_bench.to_csv(TABLES_DIR / "ml_benchmark_extended_C_D.csv", index=False)
    df_cal.to_csv(TABLES_DIR / "calibration_summary_C_D.csv", index=False)
    df_thr.to_csv(TABLES_DIR / "threshold_oof_analysis_C_D.csv", index=False)

    _plot_calibration_and_roc_pr(curve_data)
    return df_bench, df_cal, df_thr


def _plot_calibration_and_roc_pr(curve_data: dict[str, dict[str, Any]]) -> None:
    """Trace les courbes de calibration (Platt / Isotonique / Brut) et ROC/PR comparatives."""
    # 1. Courbes de calibration C et D
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=180)
    for idx, exp in enumerate(["C", "D"]):
        y_t = curve_data[exp]["y_test"]
        cal = curve_data[exp]["calibration"]["RandomForest"]
        axes[idx].plot([0, 1], [0, 1], "k--", lw=1.2, label="Calibration parfaite")
        for label, probs, col in [
            ("Brut (RF)", cal["raw"], "#3b82f6"),
            ("Platt (Sigmoid OOF)", cal["platt"], "#f59e0b"),
            ("Isotonique (OOF)", cal["isotonic"], "#10b981"),
        ]:
            frac_pos, mean_pred = calibration_curve(y_t, np.clip(probs, 0.0, 1.0), n_bins=10, strategy="uniform")
            brier = brier_score_loss(y_t, np.clip(probs, 0.0, 1.0))
            axes[idx].plot(mean_pred, frac_pos, "o-", lw=2, color=col, label=f"{label} (Brier={brier:.4f})")
        axes[idx].set_title(f"Courbe de calibration — Expérience {exp} (RandomForest)", fontweight="bold")
        axes[idx].set_xlabel("Probabilité prédite moyenne")
        axes[idx].set_ylabel("Fraction de positifs (Phishing)")
        axes[idx].grid(True, alpha=0.3)
        axes[idx].legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "calibration_curves_C_D.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Comparaison multi-modèles ROC et PR pour C et D
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=180)
    colors = {
        "RandomForest (Champion)": "#10b981",
        "HistGradientBoosting": "#3b82f6",
        "ExtraTrees": "#f59e0b",
    }
    for row_idx, exp in enumerate(["C", "D"]):
        y_t = curve_data[exp]["y_test"]
        for m_name, y_s in curve_data[exp]["models"].items():
            prec, rec, _ = precision_recall_curve(y_t, y_s)
            ap = average_precision_score(y_t, y_s)
            fpr, tpr, _ = roc_curve(y_t, y_s)
            roc_a = roc_auc_score(y_t, y_s)
            c = colors.get(m_name, "#64748b")
            axes[row_idx, 0].plot(rec, prec, lw=2, color=c, label=f"{m_name} (AP={ap:.4f})")
            axes[row_idx, 1].plot(fpr, tpr, lw=2, color=c, label=f"{m_name} (AUC={roc_a:.4f})")
        axes[row_idx, 1].plot([0, 1], [0, 1], "k--", lw=1)
        axes[row_idx, 0].set_title(f"Expérience {exp} — Precision-Recall", fontweight="bold")
        axes[row_idx, 0].set_xlabel("Rappel")
        axes[row_idx, 0].set_ylabel("Précision")
        axes[row_idx, 0].grid(True, alpha=0.3)
        axes[row_idx, 0].legend(fontsize=8.5)
        axes[row_idx, 1].set_title(f"Expérience {exp} — Courbe ROC", fontweight="bold")
        axes[row_idx, 1].set_xlabel("Taux de Faux Positifs (FPR)")
        axes[row_idx, 1].set_ylabel("Taux de Vrais Positifs (TPR)")
        axes[row_idx, 1].grid(True, alpha=0.3)
        axes[row_idx, 1].legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_pr_comparison_C_D.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_domain_leakage_sensitivity_audit() -> pd.DataFrame:
    """
    Compare la séparation par Host (référence gelée) vs la séparation stricte par
    Domaine Enregistrable (eTLD+1 via PSL) pour mesurer l'effet de l'hébergement mutualisé.
    """
    df_c = pd.read_csv(URL_FEATURES_CSV)
    df_d = pd.read_csv(HOST_FEATURES_CSV)
    df_c["RegistrableDomain"] = df_c[GROUP_COL].map(get_registrable_domain)
    df_d["RegistrableDomain"] = df_c["RegistrableDomain"]

    rows = []
    for exp, df, feat_cols in [("C", df_c, URL_ONLY_FEATURES), ("D", df_d, HOST_FEATURES)]:
        for split_name, grp_col in [("Host", GROUP_COL), ("RegistrableDomain_PSL", "RegistrableDomain")]:
            gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
            tr_idx, te_idx = next(gss.split(df, df[TARGET_COL], groups=df[grp_col].to_numpy()))
            df_tr = df.iloc[tr_idx].reset_index(drop=True)
            df_te = df.iloc[te_idx].reset_index(drop=True)

            host_ov = len(set(df_tr[GROUP_COL]) & set(df_te[GROUP_COL]))
            reg_ov = len(set(df_tr["RegistrableDomain"]) & set(df_te["RegistrableDomain"]))

            pipe = build_pipeline(
                feat_cols,
                RandomForestClassifier(n_estimators=200, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1),
                use_tld=False,
                model_name="RandomForest",
            )
            pipe.fit(df_tr[feat_cols], df_tr[TARGET_COL].to_numpy())
            y_score = pipe.predict_proba(df_te[feat_cols])[:, 1]
            m = compute_full_classification_metrics(df_te[TARGET_COL].to_numpy(), y_score, threshold=0.5)
            rows.append({
                "experiment": exp,
                "split_strategy": split_name,
                "train_rows": len(df_tr),
                "test_rows": len(df_te),
                "host_overlap": host_ov,
                "registrable_domain_overlap": reg_ov,
                "f1": round(m["f1"], 6),
                "pr_auc": round(m["pr_auc"], 6),
                "roc_auc": round(m["roc_auc"], 6),
                "fpr": round(m["fpr"], 6),
                "fnr": round(m["fnr"], 6),
                "FP": m["FP"],
                "FN": m["FN"],
            })

    df_audit = pd.DataFrame(rows)
    df_audit.to_csv(TABLES_DIR / "domain_leakage_audit.csv", index=False)
    return df_audit


def run_error_breakdown() -> pd.DataFrame:
    """Analyse structurelle des FP et FN sur le jeu de test pour C et D."""
    rows = []
    for exp, err_file in [("C", TABLES_DIR / "errors_C.csv"), ("D", TABLES_DIR / "errors_D.csv")]:
        if not err_file.is_file():
            continue
        df_err = pd.read_csv(err_file)
        text_col = "URL" if "URL" in df_err.columns else ("Domain" if "Domain" in df_err.columns else df_err.columns[0])
        for err_type in ["FP (faux alarme)", "FN (phishing manqué)"]:
            sub = df_err[df_err["error_type"] == err_type]
            if sub.empty:
                continue
            sub_vals = sub[text_col].astype(str)
            if text_col == "URL":
                n_hw = int(sub_vals.str.startswith("https://www.").sum())
                n_path = int((sub_vals.str.replace(r"^https?://[^/]+", "", regex=True).str.len() > 1).sum())
            else:
                n_hw = int(sub_vals.str.startswith("www.").sum())
                n_path = 0
            top_tlds = ", ".join(f".{k} ({v})" for k, v in sub["TLD"].value_counts().head(3).items())
            rows.append({
                "experiment": exp,
                "error_type": err_type,
                "count": len(sub),
                "https_www_or_www_count": n_hw,
                "https_www_or_www_pct": round(n_hw / len(sub) * 100.0, 2),
                "has_nonempty_path_count": n_path,
                "mean_model_score": round(float(sub["model_score"].mean()), 4),
                "median_model_score": round(float(sub["model_score"].median()), 4),
                "top_3_tlds": top_tlds,
            })
    df_eb = pd.DataFrame(rows)
    df_eb.to_csv(TABLES_DIR / "error_breakdown_C_D.csv", index=False)
    return df_eb


def run_hgb_calibrators_and_independent_check() -> pd.DataFrame:
    """
    Sauvegarde les calibrateurs OOF pour HistGradientBoosting (C et D) et effectue
    une validation indépendante par découpage groupé (OOF fit vs OOF holdout vs Test)
    afin de ne pas évaluer l'ECE sur les mêmes scores OOF ayant ajusté le calibrateur.
    """
    cal_dir = MODELS_DIR / "calibrated"
    cal_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    specs = [
        ("C", URL_FEATURES_CSV, URL_ONLY_FEATURES),
        ("D", HOST_FEATURES_CSV, HOST_FEATURES),
    ]
    for exp, csv_path, feat_cols in specs:
        df = pd.read_csv(csv_path)
        df_train, df_test = make_train_test_split(df)
        y_train = df_train[TARGET_COL].to_numpy()
        groups_train = df_train[GROUP_COL].to_numpy()
        y_test = df_test[TARGET_COL].to_numpy()
        cv = make_cv_folds(df_train)

        # Split groupé interne des OOF (50% fit calibration / 50% val indépendante calibration)
        gss_cal = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=RANDOM_STATE)
        cal_fit_idx, cal_val_idx = next(gss_cal.split(df_train, y_train, groups=groups_train))

        for m_label, pipe_path in [
            ("RandomForest", MODELS_DIR / f"best_model_{exp}.joblib"),
            ("HistGradientBoosting", MODELS_DIR / "advanced" / f"hgb_{exp}.joblib"),
        ]:
            pipe = joblib.load(pipe_path)
            if m_label == "RandomForest":
                meta = json.loads((MODELS_DIR / f"model_metadata_{exp}.json").read_text(encoding="utf-8"))
                oof_est = build_pipeline(
                    feat_cols,
                    RandomForestClassifier(
                        n_estimators=meta["best_params"]["n_estimators"],
                        max_depth=meta["best_params"]["max_depth"],
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                    use_tld=False,
                    model_name="RF_oof",
                )
            else:
                oof_est = pipe

            oof_probs = cross_val_predict(
                oof_est, df_train[feat_cols], y_train, groups=groups_train, cv=cv, method="predict_proba", n_jobs=-1
            )[:, 1]
            test_probs = pipe.predict_proba(df_test[feat_cols])[:, 1]

            # 1. Calibrateur OOF complet pour production
            full_cal = fit_oof_calibrators_and_thresholds(oof_probs, y_train)
            if m_label == "HistGradientBoosting":
                joblib.dump(
                    {
                        "platt": full_cal["platt"],
                        "isotonic": full_cal["iso"],
                        "opt_f1_threshold": full_cal["opt_f1_threshold"],
                    },
                    cal_dir / f"calibrator_{exp}_HistGradientBoosting.joblib",
                    compress=3,
                )

            # 2. Validation indépendante (ajusté sur cal_fit_idx uniquement, évalué sur cal_val_idx et test)
            split_cal = fit_oof_calibrators_and_thresholds(oof_probs[cal_fit_idx], y_train[cal_fit_idx])
            val_raw = oof_probs[cal_val_idx]
            val_platt = apply_platt(split_cal["platt"], val_raw)
            val_iso = split_cal["iso"].predict(val_raw)

            tst_platt = apply_platt(full_cal["platt"], test_probs)
            tst_iso = full_cal["iso"].predict(test_probs)

            for method_name, v_scores, t_scores in [
                ("Raw", val_raw, test_probs),
                ("Platt_Sigmoid", val_platt, tst_platt),
                ("Isotonic", val_iso, tst_iso),
            ]:
                rows.append({
                    "experiment": exp,
                    "model": m_label,
                    "calibration": method_name,
                    "indep_oof_val_brier": round(float(brier_score_loss(y_train[cal_val_idx], np.clip(v_scores, 0.0, 1.0))), 6),
                    "indep_oof_val_ece": round(compute_ece(y_train[cal_val_idx], v_scores), 6),
                    "test_brier": round(float(brier_score_loss(y_test, np.clip(t_scores, 0.0, 1.0))), 6),
                    "test_ece": round(compute_ece(y_test, t_scores), 6),
                })

    df_indep = pd.DataFrame(rows)
    df_indep.to_csv(TABLES_DIR / "calibration_independent_check.csv", index=False)
    return df_indep


def main() -> None:
    print("[ml_benchmark] 1/4 Enrichissement des métriques de protocoles A..D...")
    ext = enrich_existing_test_metrics()
    print(f"  -> {len(ext)} lignes exportées dans protocols_extended_metrics.csv")

    print("[ml_benchmark] 2/4 Benchmark étendu GridSearchCV (HistGB, ExtraTrees, RF) + Calibration OOF...")
    df_bench, df_cal, df_thr = run_experiment_c_d_benchmark()
    print(df_bench[["experiment", "model", "cv_ap_mean", "accuracy", "balanced_accuracy", "f1", "pr_auc", "fpr", "fnr", "brier_score"]].to_string(index=False))

    print("\n[ml_benchmark] 3/4 Audit sensibilité séparation Host vs Domaine Enregistrable (PSL)...")
    df_dom = run_domain_leakage_sensitivity_audit()
    print(df_dom.to_string(index=False))

    print("\n[ml_benchmark] 4/4 Analyse des erreurs FP/FN (C et D)...")
    df_err = run_error_breakdown()
    print(df_err.to_string(index=False))


if __name__ == "__main__":
    main()
