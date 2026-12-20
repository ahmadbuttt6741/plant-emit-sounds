"""
PhytoEcho AI - Complete Data Mining & KDD Analytics Engine.
Runs end-to-end Knowledge Discovery in Databases (KDD / CRISP-DM) analyses
directly on the real extracted bio-acoustic feature matrix (6,000 x 22):
  1. Data Quality Audit & Class Balance
  2. Descriptive Statistics, Outlier Counts (IQR & Z-score) & Scaling Preview
  3. 22x22 Pearson Correlation Matrix & Collinearity Analysis
  4. Feature Selection Comparison (RF Gini, ANOVA F-Score, Mutual Information)
  5. Dimensionality Reduction (PCA Scree Plot, Loadings & 2D Projection)
  6. Multi-Model Classification Benchmark (5-Fold Stratified CV + ROC/AUC + CART Rules)
  7. Unsupervised Clustering (K-Means Elbow/Silhouette, Contingency, Profiles + Hierarchical)
  8. Association Rule Mining (Pure-Python Apriori: Support, Confidence, Lift, Conviction)
  9. Anomaly Detection (Isolation Forest Score Distribution & Top Outliers)

Uses only numpy, scipy, and scikit-learn (zero heavy extra dependencies for Vercel).
"""

import os
import json
import time
import warnings
from itertools import combinations
from datetime import datetime, timezone

import numpy as np
from scipy.stats import skew, kurtosis
from sklearn.preprocessing import StandardScaler, MinMaxScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    roc_curve,
    auc,
)
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.cluster import KMeans, AgglomerativeClustering

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
CACHE_PATH = os.path.join(MODEL_DIR, "features_cache.npz")
REPORT_PATH = os.path.join(MODEL_DIR, "data_mining_report.json")
METRICS_PATH = os.path.join(MODEL_DIR, "model_metrics.json")

SHORT_CLASSES = ["Healthy", "Drought", "Heat", "Pest", "Injury"]
FULL_CLASSES = [
    "Healthy Baseline",
    "Drought Stress (Cavitation)",
    "Heat Stress (Burst & Quenched)",
    "Pest Attack (Chewing Vibration)",
    "Physical Damage (Shock Spike)",
]
CLASS_KEYS = ["healthy", "drought", "heat", "pest", "attack"]

FEATURE_NAMES = [
    "rms_energy",
    "peak_amplitude",
    "crest_factor",
    "waveform_skewness",
    "waveform_kurtosis",
    "zero_crossing_rate",
    "zcr_variance",
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_flatness",
    "energy_sub_200hz",
    "energy_low_800hz",
    "energy_mid_2500hz",
    "energy_high_6500hz",
    "energy_ultra_hz",
    "click_count",
    "clicks_per_sec",
    "ici_mean",
    "ici_std",
    "burst_temporal_ratio",
    "frame_energy_variance",
    "max_frame_to_mean_ratio",
]

FEATURE_LABELS = {
    "rms_energy": "RMS Energy",
    "peak_amplitude": "Peak Amplitude",
    "crest_factor": "Crest Factor",
    "waveform_skewness": "Waveform Skewness",
    "waveform_kurtosis": "Waveform Kurtosis",
    "zero_crossing_rate": "Zero Crossing Rate",
    "zcr_variance": "ZCR Variance",
    "spectral_centroid": "Spectral Centroid (Hz)",
    "spectral_bandwidth": "Spectral Bandwidth (Hz)",
    "spectral_flatness": "Spectral Flatness",
    "energy_sub_200hz": "Energy < 200 Hz",
    "energy_low_800hz": "Energy 200–800 Hz",
    "energy_mid_2500hz": "Energy 800–2500 Hz",
    "energy_high_6500hz": "Energy 2.5–6.5 kHz",
    "energy_ultra_hz": "Energy > 6.5 kHz",
    "click_count": "Click Count",
    "clicks_per_sec": "Clicks / Sec",
    "ici_mean": "ICI Mean (s)",
    "ici_std": "ICI Std (s)",
    "burst_temporal_ratio": "Burst Temporal Ratio",
    "frame_energy_variance": "Frame Energy Variance",
    "max_frame_to_mean_ratio": "Max Frame/Mean Ratio",
}

FEATURE_DOMAINS = {
    "rms_energy": "Time-Domain",
    "peak_amplitude": "Time-Domain",
    "crest_factor": "Time-Domain",
    "waveform_skewness": "Statistical",
    "waveform_kurtosis": "Statistical",
    "zero_crossing_rate": "Time-Domain",
    "zcr_variance": "Time-Domain",
    "spectral_centroid": "Spectral",
    "spectral_bandwidth": "Spectral",
    "spectral_flatness": "Spectral",
    "energy_sub_200hz": "Frequency Band",
    "energy_low_800hz": "Frequency Band",
    "energy_mid_2500hz": "Frequency Band",
    "energy_high_6500hz": "Frequency Band",
    "energy_ultra_hz": "Frequency Band",
    "click_count": "Cavitation Impulse",
    "clicks_per_sec": "Cavitation Impulse",
    "ici_mean": "Cavitation Impulse",
    "ici_std": "Cavitation Impulse",
    "burst_temporal_ratio": "Temporal Burst",
    "frame_energy_variance": "Temporal Burst",
    "max_frame_to_mean_ratio": "Temporal Burst",
}


def _clean_float(val, digits=4):
    if not np.isfinite(val):
        return 0.0
    return round(float(val), digits)


def _compute_data_overview(X, y):
    n_rows, n_cols = X.shape
    nan_count = int(np.isnan(X).sum())
    inf_count = int(np.isinf(X).sum())

    # Exact duplicate row detection
    rounded = np.round(X, 6)
    _, unique_idx = np.unique(rounded, axis=0, return_index=True)
    duplicate_rows = int(n_rows - len(unique_idx))

    # Near-zero variance check
    stds = np.std(X, axis=0)
    zero_var_features = [FEATURE_NAMES[i] for i, s in enumerate(stds) if s < 1e-8]

    class_dist = []
    for c_idx in range(len(SHORT_CLASSES)):
        cnt = int(np.sum(y == c_idx))
        class_dist.append({
            "class_id": c_idx,
            "key": CLASS_KEYS[c_idx],
            "label": SHORT_CLASSES[c_idx],
            "full_name": FULL_CLASSES[c_idx],
            "count": cnt,
            "pct": _clean_float(100.0 * cnt / n_rows, 2),
        })

    domain_counts = {}
    for fn in FEATURE_NAMES:
        dom = FEATURE_DOMAINS[fn]
        domain_counts[dom] = domain_counts.get(dom, 0) + 1

    return {
        "total_records": int(n_rows),
        "total_features": int(n_cols),
        "total_classes": len(SHORT_CLASSES),
        "missing_values": nan_count,
        "infinite_values": inf_count,
        "duplicate_rows": duplicate_rows,
        "unique_rows": int(len(unique_idx)),
        "zero_variance_features": zero_var_features,
        "is_balanced": bool(max(d["count"] for d in class_dist) - min(d["count"] for d in class_dist) == 0),
        "data_quality_score": _clean_float(
            100.0 * (1.0 - (nan_count + inf_count) / max(1, n_rows * n_cols))
            * (1.0 - 0.5 * duplicate_rows / max(1, n_rows)),
            2,
        ),
        "matrix_size_kb": _clean_float(X.nbytes / 1024.0, 1),
        "class_distribution": class_dist,
        "domain_breakdown": [{"domain": k, "count": v} for k, v in domain_counts.items()],
        "preprocessing_steps": [
            {"step": 1, "name": "Audio Standardization", "detail": "Mono downmix, 22,050 Hz resampling, DC offset removal, 5.0 s framing"},
            {"step": 2, "name": "Missing & Integrity Audit", "detail": f"Checked {n_rows * n_cols:,} cells — {nan_count} NaNs, {inf_count} Infs, {duplicate_rows} duplicate rows"},
            {"step": 3, "name": "Outlier Diagnostics", "detail": "IQR (1.5×IQR fence) & Z-score (|z| > 3) inspection + Isolation Forest scoring"},
            {"step": 4, "name": "Feature Scaling", "detail": "Z-score Standardization (μ=0, σ=1) inside CV folds to prevent data leakage"},
            {"step": 5, "name": "Feature Discretization", "detail": "Quantile binning (Low / Medium / High) for Apriori Association Rule Mining"},
            {"step": 6, "name": "Relevance Filtering", "detail": "Trained Bio-Acoustic Gate rejects speech, static, silence & clipping"},
        ],
    }


def _compute_descriptive_stats(X, y):
    stats = []
    total_iqr_outliers = 0
    total_z_outliers = 0
    scaler_z = StandardScaler()
    scaler_mm = MinMaxScaler()
    Xz = scaler_z.fit_transform(X)
    Xmm = scaler_mm.fit_transform(X)

    for j, name in enumerate(FEATURE_NAMES):
        col = X[:, j]
        q1, med, q3 = np.percentile(col, [25, 50, 75])
        iqr = q3 - q1
        low_f = q1 - 1.5 * iqr
        high_f = q3 + 1.5 * iqr
        iqr_cnt = int(np.sum((col < low_f) | (col > high_f)))
        z_cnt = int(np.sum(np.abs(Xz[:, j]) > 3.0))
        total_iqr_outliers += iqr_cnt
        total_z_outliers += z_cnt

        col_std = float(np.std(col))
        s_val = float(skew(col)) if col_std > 1e-9 else 0.0
        k_val = float(kurtosis(col)) if col_std > 1e-9 else 0.0

        # Class-wise mean for quick pattern inspection
        class_means = [_clean_float(np.mean(col[y == c]), 4) for c in range(len(SHORT_CLASSES))]

        stats.append({
            "index": j,
            "name": name,
            "label": FEATURE_LABELS[name],
            "domain": FEATURE_DOMAINS[name],
            "mean": _clean_float(np.mean(col), 4),
            "std": _clean_float(col_std, 4),
            "min": _clean_float(np.min(col), 4),
            "q1": _clean_float(q1, 4),
            "median": _clean_float(med, 4),
            "q3": _clean_float(q3, 4),
            "max": _clean_float(np.max(col), 4),
            "skewness": _clean_float(s_val, 2),
            "kurtosis": _clean_float(k_val, 2),
            "iqr_outliers": iqr_cnt,
            "iqr_outlier_pct": _clean_float(100.0 * iqr_cnt / len(col), 2),
            "z_outliers": z_cnt,
            "z_outlier_pct": _clean_float(100.0 * z_cnt / len(col), 2),
            "class_means": class_means,
        })

    # Scaling preview (first 5 stratified records across 6 key features)
    preview_feats = ["rms_energy", "crest_factor", "spectral_centroid", "click_count", "clicks_per_sec", "burst_temporal_ratio"]
    preview_idxs = [FEATURE_NAMES.index(fn) for fn in preview_feats]
    sample_rows = [int(np.where(y == c)[0][0]) for c in range(len(SHORT_CLASSES))]
    scaling_preview = []
    for r in sample_rows:
        scaling_preview.append({
            "record_id": r,
            "class_label": SHORT_CLASSES[int(y[r])],
            "raw": {preview_feats[k]: _clean_float(X[r, idx], 4) for k, idx in enumerate(preview_idxs)},
            "zscore": {preview_feats[k]: _clean_float(Xz[r, idx], 3) for k, idx in enumerate(preview_idxs)},
            "minmax": {preview_feats[k]: _clean_float(Xmm[r, idx], 3) for k, idx in enumerate(preview_idxs)},
        })

    return {
        "features": stats,
        "total_iqr_outlier_cells": total_iqr_outliers,
        "total_z_outlier_cells": total_z_outliers,
        "scaling_preview_features": [FEATURE_LABELS[fn] for fn in preview_feats],
        "scaling_preview_keys": preview_feats,
        "scaling_preview": scaling_preview,
    }


def _compute_correlation(X):
    corr = np.corrcoef(X, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    matrix = [[_clean_float(corr[i, j], 3) for j in range(corr.shape[1])] for i in range(corr.shape[0])]

    pairs = []
    n = corr.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            r = float(corr[i, j])
            pairs.append({
                "feature_a": FEATURE_LABELS[FEATURE_NAMES[i]],
                "feature_b": FEATURE_LABELS[FEATURE_NAMES[j]],
                "r": _clean_float(r, 3),
                "abs_r": _clean_float(abs(r), 3),
                "direction": "Positive" if r >= 0 else "Negative",
            })

    top_positive = sorted([p for p in pairs if p["r"] > 0], key=lambda x: x["r"], reverse=True)[:8]
    top_negative = sorted([p for p in pairs if p["r"] < 0], key=lambda x: x["r"])[:8]
    collinear_count = sum(1 for p in pairs if p["abs_r"] >= 0.85)

    return {
        "labels": [FEATURE_LABELS[fn] for fn in FEATURE_NAMES],
        "keys": FEATURE_NAMES,
        "matrix": matrix,
        "top_positive": top_positive,
        "top_negative": top_negative,
        "collinear_pairs_ge_085": collinear_count,
    }


def _compute_feature_selection(X, y):
    # 1. Random Forest Gini Importance (calibrated pipeline matching production)
    rf = RandomForestClassifier(
        n_estimators=120, max_depth=4, min_samples_leaf=25, random_state=42, class_weight="balanced"
    )
    rf.fit(X, y)
    rf_imp = rf.feature_importances_

    # 2. ANOVA F-Score
    f_vals, p_vals = f_classif(X, y)
    f_vals = np.nan_to_num(f_vals, nan=0.0, posinf=0.0)
    p_vals = np.nan_to_num(p_vals, nan=1.0)

    # 3. Mutual Information (Info Gain equivalent)
    mi_vals = mutual_info_classif(X, y, random_state=42, n_neighbors=5)

    # Normalized composite score (0..100)
    rf_norm = rf_imp / (np.max(rf_imp) + 1e-12)
    f_norm = f_vals / (np.max(f_vals) + 1e-12)
    mi_norm = mi_vals / (np.max(mi_vals) + 1e-12)
    composite = (rf_norm + f_norm + mi_norm) / 3.0 * 100.0

    rows = []
    for j, name in enumerate(FEATURE_NAMES):
        rows.append({
            "name": name,
            "label": FEATURE_LABELS[name],
            "domain": FEATURE_DOMAINS[name],
            "rf_importance_pct": _clean_float(rf_imp[j] * 100.0, 2),
            "anova_f_score": _clean_float(f_vals[j], 2),
            "anova_p_value": f"{p_vals[j]:.2e}" if p_vals[j] > 0 else "<1e-300",
            "mutual_info": _clean_float(mi_vals[j], 4),
            "composite_score": _clean_float(composite[j], 1),
        })

    rows.sort(key=lambda x: x["composite_score"], reverse=True)
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank
    return rows


def _compute_pca(X_scaled, y):
    pca = PCA(random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)

    pcs_90 = int(np.searchsorted(cum, 0.90) + 1)
    pcs_95 = int(np.searchsorted(cum, 0.95) + 1)

    scree = []
    for i in range(len(evr)):
        scree.append({
            "pc": f"PC{i + 1}",
            "variance_pct": _clean_float(evr[i] * 100.0, 2),
            "cumulative_pct": _clean_float(cum[i] * 100.0, 2),
        })

    # Top absolute loadings for PC1 and PC2
    def top_loadings(comp_idx):
        weights = pca.components_[comp_idx]
        idxs = np.argsort(np.abs(weights))[::-1][:6]
        return [
            {
                "feature": FEATURE_LABELS[FEATURE_NAMES[i]],
                "loading": _clean_float(weights[i], 3),
                "direction": "Positive" if weights[i] >= 0 else "Negative",
            }
            for i in idxs
        ]

    # Stratified sample of 750 points (150 per class) for interactive 2D scatter
    rng = np.random.RandomState(42)
    sample_indices = []
    for c in range(len(SHORT_CLASSES)):
        c_idxs = np.where(y == c)[0]
        chosen = rng.choice(c_idxs, size=min(150, len(c_idxs)), replace=False)
        sample_indices.extend(chosen.tolist())
    sample_indices = np.array(sample_indices)

    return X_pca, sample_indices, {
        "pc1_variance_pct": _clean_float(evr[0] * 100.0, 2),
        "pc2_variance_pct": _clean_float(evr[1] * 100.0, 2),
        "pc3_variance_pct": _clean_float(evr[2] * 100.0, 2),
        "pcs_for_90_pct": pcs_90,
        "pcs_for_95_pct": pcs_95,
        "scree": scree,
        "pc1_loadings": top_loadings(0),
        "pc2_loadings": top_loadings(1),
    }


def _compute_classification_benchmark(X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model_defs = [
        (
            "rf_calibrated",
            "Random Forest (Deployed)",
            "Regularized Ensemble (120 trees, depth=4)",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(
                    n_estimators=120, max_depth=4, min_samples_leaf=25,
                    random_state=42, class_weight="balanced"
                )),
            ]),
            True,
        ),
        (
            "decision_tree",
            "Decision Tree (CART)",
            "Interpretable Rule Tree (depth=6)",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", DecisionTreeClassifier(
                    max_depth=6, min_samples_leaf=15, random_state=42, class_weight="balanced"
                )),
            ]),
            False,
        ),
        (
            "knn",
            "K-Nearest Neighbors (KNN)",
            "Instance-Based Learner (k=7, Euclidean)",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=7, weights="distance")),
            ]),
            False,
        ),
        (
            "svm_rbf",
            "SVM (RBF Kernel)",
            "Maximum-Margin Kernel Classifier (C=1.0)",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=1.0, random_state=42)),
            ]),
            False,
        ),
        (
            "logreg",
            "Logistic Regression",
            "Multinomial Linear Model (L2, C=1.0)",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]),
            False,
        ),
        (
            "naive_bayes",
            "Gaussian Naive Bayes",
            "Probabilistic Bayes Classifier",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", GaussianNB()),
            ]),
            False,
        ),
    ]

    results = []
    roc_data = []

    for key, name, desc, pipe, is_deployed in model_defs:
        t0 = time.perf_counter()
        cv_scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
        y_pred = cross_val_predict(pipe, X, y, cv=cv)
        elapsed = time.perf_counter() - t0

        acc = accuracy_score(y, y_pred) * 100.0
        prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(y, y_pred, average="macro", zero_division=0)
        _, _, f1_w, _ = precision_recall_fscore_support(y, y_pred, average="weighted", zero_division=0)
        p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(y, y_pred, average=None, zero_division=0)
        cm = confusion_matrix(y, y_pred).tolist()

        per_class = []
        for c in range(len(SHORT_CLASSES)):
            per_class.append({
                "label": SHORT_CLASSES[c],
                "full_name": FULL_CLASSES[c],
                "precision": _clean_float(p_cls[c] * 100.0, 2),
                "recall": _clean_float(r_cls[c] * 100.0, 2),
                "f1": _clean_float(f1_cls[c] * 100.0, 2),
                "support": int(sup_cls[c]),
            })

        results.append({
            "key": key,
            "name": name,
            "description": desc,
            "is_deployed": is_deployed,
            "cv_accuracy": _clean_float(np.mean(cv_scores) * 100.0, 2),
            "cv_std": _clean_float(np.std(cv_scores) * 100.0, 2),
            "overall_accuracy": _clean_float(acc, 2),
            "macro_precision": _clean_float(prec_m * 100.0, 2),
            "macro_recall": _clean_float(rec_m * 100.0, 2),
            "macro_f1": _clean_float(f1_m * 100.0, 2),
            "weighted_f1": _clean_float(f1_w * 100.0, 2),
            "eval_time_sec": _clean_float(elapsed, 2),
            "fold_scores": [_clean_float(s * 100.0, 2) for s in cv_scores],
            "confusion_matrix": cm,
            "per_class": per_class,
        })

        # Compute OOF ROC Curves for the deployed Random Forest
        if is_deployed:
            y_proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")
            y_bin = label_binarize(y, classes=list(range(len(SHORT_CLASSES))))
            for c in range(len(SHORT_CLASSES)):
                fpr, tpr, _ = roc_curve(y_bin[:, c], y_proba[:, c])
                roc_auc = auc(fpr, tpr)
                # Downsample to ~40 evenly spaced points for compact JSON
                if len(fpr) > 45:
                    idxs = np.linspace(0, len(fpr) - 1, 45, dtype=int)
                    fpr_s, tpr_s = fpr[idxs], tpr[idxs]
                else:
                    fpr_s, tpr_s = fpr, tpr
                roc_data.append({
                    "class_id": c,
                    "label": SHORT_CLASSES[c],
                    "auc": _clean_float(roc_auc, 4),
                    "points": [
                        [_clean_float(fp, 4), _clean_float(tp, 4)]
                        for fp, tp in zip(fpr_s, tpr_s)
                    ],
                })

    # Fit interpretable shallow Decision Tree (depth=4) on raw unscaled features for human-readable rules
    dt_rules_model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=25, random_state=42)
    dt_rules_model.fit(X, y)
    tree_acc = cross_val_score(dt_rules_model, X, y, cv=cv, scoring="accuracy").mean() * 100.0
    rules_text = export_text(dt_rules_model, feature_names=[FEATURE_NAMES[i] for i in range(len(FEATURE_NAMES))], decimals=3)

    # Also extract clean IF-THEN rules from root-to-leaf paths
    tree_obj = dt_rules_model.tree_
    extracted_rules = []

    def recurse(node, conditions):
        if tree_obj.feature[node] != -2:
            feat_name = FEATURE_NAMES[tree_obj.feature[node]]
            th = tree_obj.threshold[node]
            recurse(tree_obj.children_left[node], conditions + [f"{feat_name} <= {th:.3f}"])
            recurse(tree_obj.children_right[node], conditions + [f"{feat_name} > {th:.3f}"])
        else:
            probs = tree_obj.value[node][0]
            total = float(np.sum(probs))
            raw_count = int(tree_obj.n_node_samples[node])
            cls_idx = int(np.argmax(probs))
            conf = float(probs[cls_idx] / total) if total > 0 else 0.0
            extracted_rules.append({
                "conditions": conditions,
                "predicted_class": SHORT_CLASSES[cls_idx],
                "predicted_full": FULL_CLASSES[cls_idx],
                "support": raw_count,
                "support_pct": _clean_float(100.0 * raw_count / len(y), 2),
                "purity_pct": _clean_float(conf * 100.0, 1),
            })

    recurse(0, [])
    extracted_rules.sort(key=lambda r: (r["support"], r["purity_pct"]), reverse=True)

    return {
        "models": results,
        "roc_curves": roc_data,
        "decision_tree_rules": {
            "depth": 4,
            "cv_accuracy": _clean_float(tree_acc, 2),
            "tree_text": rules_text,
            "rules": extracted_rules,
        },
        "cv_folds": 5,
    }


def _cluster_purity(y_true, y_cluster):
    cm = confusion_matrix(y_true, y_cluster)
    return float(np.sum(np.max(cm, axis=0)) / len(y_true))


def _compute_clustering(X_scaled, y, sample_indices):
    elbow = []
    # Deterministic subsample for fast exact silhouette computation
    rng = np.random.RandomState(42)
    sil_idx = rng.choice(len(X_scaled), size=min(2000, len(X_scaled)), replace=False)

    k5_labels = None
    k5_centers = None
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled[sil_idx], labels[sil_idx]))
        dbi = float(davies_bouldin_score(X_scaled, labels))
        elbow.append({
            "k": k,
            "inertia": _clean_float(km.inertia_, 1),
            "silhouette": _clean_float(sil, 4),
            "davies_bouldin": _clean_float(dbi, 4),
        })
        if k == 5:
            k5_labels = labels
            k5_centers = km.cluster_centers_

    # Contingency matrix (rows = Cluster 0..4, cols = True Class 0..4)
    contingency = []
    profiles = []
    for cl in range(5):
        mask = k5_labels == cl
        counts = [int(np.sum(y[mask] == c)) for c in range(len(SHORT_CLASSES))]
        total_c = int(np.sum(mask))
        dom_cls = int(np.argmax(counts))
        purity = float(counts[dom_cls] / max(1, total_c))

        contingency.append({
            "cluster": f"Cluster {cl}",
            "size": total_c,
            "dominant_class": SHORT_CLASSES[dom_cls],
            "purity_pct": _clean_float(purity * 100.0, 1),
            "counts": counts,
        })

        # Top 4 defining z-score deviations for this cluster centroid
        center = k5_centers[cl]
        top_idxs = np.argsort(np.abs(center))[::-1][:4]
        traits = [
            {
                "feature": FEATURE_LABELS[FEATURE_NAMES[idx]],
                "z_score": _clean_float(center[idx], 2),
                "level": "High" if center[idx] > 0.35 else ("Low" if center[idx] < -0.35 else "Near Avg"),
            }
            for idx in top_idxs
        ]
        profiles.append({
            "cluster": f"Cluster {cl}",
            "size": total_c,
            "dominant_class": SHORT_CLASSES[dom_cls],
            "traits": traits,
        })

    # Overall K=5 external validation metrics
    km_ari = float(adjusted_rand_score(y, k5_labels))
    km_nmi = float(normalized_mutual_info_score(y, k5_labels))
    km_purity = _cluster_purity(y, k5_labels)
    km_sil = next(e["silhouette"] for e in elbow if e["k"] == 5)
    km_dbi = next(e["davies_bouldin"] for e in elbow if e["k"] == 5)

    # Hierarchical (Agglomerative Ward) comparison on stratified 1,000-record subset
    sub_idx = []
    for c in range(len(SHORT_CLASSES)):
        c_idxs = np.where(y == c)[0]
        sub_idx.extend(rng.choice(c_idxs, size=min(200, len(c_idxs)), replace=False).tolist())
    sub_idx = np.array(sub_idx)
    agg = AgglomerativeClustering(n_clusters=5, linkage="ward")
    agg_labels = agg.fit_predict(X_scaled[sub_idx])
    agg_metrics = {
        "method": "Agglomerative (Ward Linkage, n=1,000)",
        "silhouette": _clean_float(silhouette_score(X_scaled[sub_idx], agg_labels), 4),
        "davies_bouldin": _clean_float(davies_bouldin_score(X_scaled[sub_idx], agg_labels), 4),
        "ari": _clean_float(adjusted_rand_score(y[sub_idx], agg_labels), 4),
        "nmi": _clean_float(normalized_mutual_info_score(y[sub_idx], agg_labels), 4),
        "purity_pct": _clean_float(_cluster_purity(y[sub_idx], agg_labels) * 100.0, 2),
    }

    return k5_labels[sample_indices], {
        "elbow_curve": elbow,
        "kmeans_k5": {
            "method": "K-Means (k=5, Full n=6,000)",
            "silhouette": km_sil,
            "davies_bouldin": km_dbi,
            "ari": _clean_float(km_ari, 4),
            "nmi": _clean_float(km_nmi, 4),
            "purity_pct": _clean_float(km_purity * 100.0, 2),
        },
        "hierarchical_k5": agg_metrics,
        "contingency": contingency,
        "profiles": profiles,
    }


def _compute_apriori_rules(X, y, top_features_rows):
    """
    Pure-NumPy Apriori Association Rule Mining on discretized bio-acoustic attributes.
    Bins the top 8 informative features into terciles (Low / Med / High) plus the Class label.
    """
    # Drop perfectly collinear duplicate 'clicks_per_sec' (r=1.0 with click_count on 5s clips)
    # so mined association rules are non-redundant and interpretable
    selected_feats = [r["name"] for r in top_features_rows if r["name"] != "clicks_per_sec"][:8]
    # Ensure meaningful physical feature names are readable
    short_item_names = {
        "burst_temporal_ratio": "BurstRatio",
        "frame_energy_variance": "FrameVar",
        "ici_mean": "ICI_Mean",
        "ici_std": "ICI_Std",
        "click_count": "Clicks",
        "clicks_per_sec": "Clicks/s",
        "waveform_kurtosis": "Kurtosis",
        "waveform_skewness": "Skewness",
        "energy_high_6500hz": "HighBand",
        "energy_ultra_hz": "UltraBand",
        "energy_mid_2500hz": "MidBand",
        "energy_low_800hz": "LowBand",
        "energy_sub_200hz": "SubBand",
        "crest_factor": "Crest",
        "rms_energy": "RMS",
        "peak_amplitude": "Peak",
        "zero_crossing_rate": "ZCR",
        "zcr_variance": "ZCR_Var",
        "spectral_centroid": "Centroid",
        "spectral_bandwidth": "Bandwidth",
        "spectral_flatness": "Flatness",
        "max_frame_to_mean_ratio": "MaxFrameRatio",
    }

    n = len(X)
    item_masks = {}  # item_str -> boolean numpy array of length n

    binning_summary = []
    for fn in selected_feats:
        idx = FEATURE_NAMES.index(fn)
        col = X[:, idx]
        q33, q66 = np.percentile(col, [33.33, 66.67])
        short = short_item_names.get(fn, fn)

        # Handle tied quantiles gracefully (e.g., many zeros in click_count/ici_mean)
        if abs(q66 - q33) < 1e-9:
            med_nonzero = float(np.median(col[col > q33])) if np.any(col > q33) else q33
            low_mask = col <= q33
            high_mask = col > med_nonzero
            med_mask = (~low_mask) & (~high_mask)
            binning_summary.append({
                "feature": FEATURE_LABELS[fn],
                "item_prefix": short,
                "low": f"<= {q33:.3f}",
                "med": f"({q33:.3f}, {med_nonzero:.3f}]",
                "high": f"> {med_nonzero:.3f}",
            })
        else:
            low_mask = col <= q33
            med_mask = (col > q33) & (col <= q66)
            high_mask = col > q66
            binning_summary.append({
                "feature": FEATURE_LABELS[fn],
                "item_prefix": short,
                "low": f"<= {q33:.3f}",
                "med": f"({q33:.3f}, {q66:.3f}]",
                "high": f"> {q66:.3f}",
            })

        for label, mask in [("Low", low_mask), ("Med", med_mask), ("High", high_mask)]:
            if int(mask.sum()) > 0:
                item_masks[f"{short}={label}"] = mask

    for c_idx, cls_name in enumerate(SHORT_CLASSES):
        item_masks[f"Class={cls_name}"] = (y == c_idx)

    min_support = 0.06
    min_conf = 0.65
    min_lift = 1.25
    max_len = 3

    # L1
    freq_itemsets = {}  # frozenset -> support
    items_l1 = []
    for item, mask in item_masks.items():
        sup = float(np.mean(mask))
        if sup >= min_support:
            fs = frozenset([item])
            freq_itemsets[fs] = sup
            items_l1.append(fs)

    # Helper for fast vectorized support via boolean intersection
    def support_of(fs):
        if fs in freq_itemsets:
            return freq_itemsets[fs]
        arr = None
        for it in fs:
            m = item_masks[it]
            arr = m if arr is None else (arr & m)
        return float(np.mean(arr))

    # L2 and L3 (prune duplicates from same feature prefix)
    def same_feature(a, b):
        return a.split("=")[0] == b.split("=")[0]

    current_level = items_l1
    level_counts = {1: len(items_l1)}
    for k in range(2, max_len + 1):
        candidates = set()
        curr_list = list(current_level)
        for i in range(len(curr_list)):
            for j in range(i + 1, len(curr_list)):
                u = curr_list[i] | curr_list[j]
                if len(u) == k:
                    # Reject itemsets containing two bins of the same attribute
                    prefixes = [x.split("=")[0] for x in u]
                    if len(prefixes) == len(set(prefixes)):
                        candidates.add(u)
        next_level = []
        for cand in candidates:
            sup = support_of(cand)
            if sup >= min_support:
                freq_itemsets[cand] = sup
                next_level.append(cand)
        level_counts[k] = len(next_level)
        current_level = next_level
        if not current_level:
            break

    # Generate association rules
    class_rules = []
    feature_rules = []

    for itemset, sup in freq_itemsets.items():
        if len(itemset) < 2:
            continue
        items_sorted = sorted(itemset)
        for cons_item in items_sorted:
            antecedent = itemset - {cons_item}
            # Avoid trivial feature-pair rules when both are obvious copies? No, keep honest and let lift show!
            sup_a = freq_itemsets.get(antecedent)
            sup_b = freq_itemsets.get(frozenset([cons_item]))
            if not sup_a or not sup_b:
                continue
            conf = sup / sup_a
            lift = conf / sup_b
            if conf >= min_conf and lift >= min_lift:
                conviction = (1.0 - sup_b) / (1.0 - conf) if conf < 0.9999 else 99.9
                leverage = sup - (sup_a * sup_b)
                rule = {
                    "antecedent": sorted(antecedent),
                    "consequent": cons_item,
                    "support_pct": _clean_float(sup * 100.0, 2),
                    "confidence_pct": _clean_float(conf * 100.0, 1),
                    "lift": _clean_float(lift, 2),
                    "conviction": _clean_float(min(conviction, 99.9), 2),
                    "leverage": _clean_float(leverage, 4),
                    "count": int(round(sup * n)),
                }
                if cons_item.startswith("Class=") and not any(a.startswith("Class=") for a in antecedent):
                    class_rules.append(rule)
                elif not cons_item.startswith("Class=") and not any(a.startswith("Class=") for a in antecedent):
                    feature_rules.append(rule)

    class_rules.sort(key=lambda r: (r["lift"], r["confidence_pct"], r["support_pct"]), reverse=True)
    feature_rules.sort(key=lambda r: (r["lift"], r["confidence_pct"], r["support_pct"]), reverse=True)

    return {
        "min_support_pct": _clean_float(min_support * 100.0, 1),
        "min_confidence_pct": _clean_float(min_conf * 100.0, 1),
        "min_lift": min_lift,
        "selected_features": [FEATURE_LABELS[fn] for fn in selected_feats],
        "binning_summary": binning_summary,
        "frequent_itemsets_total": len(freq_itemsets),
        "itemsets_by_size": [{"size": k, "count": v} for k, v in sorted(level_counts.items())],
        "class_rules_total": len(class_rules),
        "feature_rules_total": len(feature_rules),
        "class_rules": class_rules[:35],
        "feature_rules": feature_rules[:20],
    }


def _compute_anomaly_detection(X_scaled, X, y, sample_indices):
    iso = IsolationForest(n_estimators=120, contamination=0.05, random_state=42)
    preds = iso.fit_predict(X_scaled)  # -1 = anomaly, 1 = normal
    scores = iso.decision_function(X_scaled)  # lower = more anomalous

    is_anom = preds == -1
    total_anom = int(np.sum(is_anom))

    per_class = []
    for c in range(len(SHORT_CLASSES)):
        mask = y == c
        c_anom = int(np.sum(is_anom[mask]))
        c_tot = int(np.sum(mask))
        per_class.append({
            "label": SHORT_CLASSES[c],
            "total": c_tot,
            "anomalies": c_anom,
            "rate_pct": _clean_float(100.0 * c_anom / max(1, c_tot), 2),
        })

    # Histogram of anomaly decision scores (20 bins)
    hist_counts, hist_edges = np.histogram(scores, bins=20)
    histogram = []
    for i in range(len(hist_counts)):
        histogram.append({
            "bin_start": _clean_float(hist_edges[i], 3),
            "bin_end": _clean_float(hist_edges[i + 1], 3),
            "label": f"{hist_edges[i]:.2f}",
            "count": int(hist_counts[i]),
            "is_outlier_region": bool(hist_edges[i + 1] <= 0.0),
        })

    # Top 15 most extreme anomalies with their top 3 highest-|z| features
    top_anom_idx = np.argsort(scores)[:15]
    top_anomalies = []
    for idx in top_anom_idx:
        z_row = X_scaled[idx]
        ext_feats = np.argsort(np.abs(z_row))[::-1][:3]
        drivers = [
            f"{FEATURE_LABELS[FEATURE_NAMES[f]]} (z={z_row[f]:+.2f})"
            for f in ext_feats
        ]
        top_anomalies.append({
            "record_id": int(idx),
            "class_label": SHORT_CLASSES[int(y[idx])],
            "score": _clean_float(scores[idx], 4),
            "top_drivers": drivers,
        })

    return is_anom[sample_indices], {
        "algorithm": "Isolation Forest (120 trees, contamination=5%)",
        "total_records": int(len(X)),
        "total_anomalies": total_anom,
        "anomaly_rate_pct": _clean_float(100.0 * total_anom / len(X), 2),
        "threshold": 0.0,
        "min_score": _clean_float(np.min(scores), 4),
        "max_score": _clean_float(np.max(scores), 4),
        "mean_score": _clean_float(np.mean(scores), 4),
        "per_class": per_class,
        "histogram": histogram,
        "top_anomalies": top_anomalies,
    }


def run_full_data_mining_pipeline(save_json=True):
    """Executes all 9 Data Mining stages and writes data_mining_report.json."""
    t_start = time.perf_counter()
    print("=" * 64)
    print("PhytoEcho AI - Complete Data Mining & KDD Pipeline")
    print("=" * 64)

    if not os.path.exists(CACHE_PATH):
        raise FileNotFoundError(f"Feature cache not found at {CACHE_PATH}")

    cdata = np.load(CACHE_PATH)
    X = cdata["X_feats"].astype(np.float64)
    y = cdata["y_labels"].astype(np.int32)
    print(f"[1/8] Loaded real feature matrix: X={X.shape}, y={y.shape}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("[2/8] Auditing data quality & class balance...")
    overview = _compute_data_overview(X, y)

    print("[3/8] Computing descriptive statistics, IQR/Z outliers & scaling preview...")
    descriptive = _compute_descriptive_stats(X, y)

    print("[4/8] Computing 22x22 Pearson correlation matrix...")
    correlation = _compute_correlation(X)

    print("[5/8] Ranking features (RF Gini, ANOVA F-Score, Mutual Info)...")
    feature_selection = _compute_feature_selection(X, y)

    print("[6/8] Running PCA dimensionality reduction...")
    X_pca, sample_indices, pca_info = _compute_pca(X_scaled, y)

    print("[7/8] Benchmarking 6 classifiers (5-Fold Stratified CV + ROC + CART rules)...")
    classification = _compute_classification_benchmark(X, y)

    print("[8/8] Running K-Means/Hierarchical clustering, Apriori rules & Isolation Forest...")
    sample_clusters, clustering = _compute_clustering(X_scaled, y, sample_indices)
    apriori = _compute_apriori_rules(X, y, feature_selection)
    sample_anoms, anomalies = _compute_anomaly_detection(X_scaled, X, y, sample_indices)

    # Combined 2D scatter points (750 stratified points) for True Class / Cluster / Anomaly toggle
    scatter_points = []
    for k, idx in enumerate(sample_indices):
        scatter_points.append({
            "id": int(idx),
            "x": _clean_float(X_pca[idx, 0], 3),
            "y": _clean_float(X_pca[idx, 1], 3),
            "cls": int(y[idx]),
            "cluster": int(sample_clusters[k]),
            "anom": bool(sample_anoms[k]),
        })

    # Dataset Explorer sample rows (first 10 per class = 50 representative rows)
    explorer_rows = []
    for c in range(len(SHORT_CLASSES)):
        c_idxs = np.where(y == c)[0][:10]
        for r in c_idxs:
            row = {"record_id": int(r), "class_label": SHORT_CLASSES[c]}
            for j, fn in enumerate(FEATURE_NAMES):
                row[fn] = _clean_float(X[r, j], 4)
            explorer_rows.append(row)

    total_time = time.perf_counter() - t_start

    # Pull workspace voice counts if available from model_metrics.json
    total_project_voices = 21075
    curated_dataset_samples = 6562
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as mf:
                m = json.load(mf)
            total_project_voices = int(m.get("total_project_voices", total_project_voices))
            curated_dataset_samples = int(m.get("curated_dataset_samples", curated_dataset_samples))
        except Exception:
            pass

    report = {
        "meta": {
            "project": "PhytoEcho AI — Plant Bio-Acoustic Data Mining System",
            "institution": "Department Of Computer Science, University Of Narowal",
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "pipeline_runtime_sec": _clean_float(total_time, 2),
            "total_project_voices": total_project_voices,
            "curated_dataset_samples": curated_dataset_samples,
            "feature_matrix_shape": [int(X.shape[0]), int(X.shape[1])],
            "classes": SHORT_CLASSES,
            "full_classes": FULL_CLASSES,
            "class_keys": CLASS_KEYS,
            "feature_names": FEATURE_NAMES,
            "feature_labels": FEATURE_LABELS,
        },
        "overview": overview,
        "descriptive_stats": descriptive,
        "correlation": correlation,
        "feature_selection": feature_selection,
        "pca": pca_info,
        "scatter_points": scatter_points,
        "classification": classification,
        "clustering": clustering,
        "apriori": apriori,
        "anomalies": anomalies,
        "explorer_rows": explorer_rows,
    }

    if save_json:
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, separators=(",", ":"))
        sz_kb = os.path.getsize(REPORT_PATH) / 1024.0
        print("-" * 64)
        print(f"Saved report: {REPORT_PATH} ({sz_kb:.1f} KB)")
        print(f"Completed full KDD pipeline in {total_time:.2f}s")
        print("-" * 64)

        # Print quick executive summary
        print("\nModel Comparison Summary (5-Fold Stratified CV):")
        for m in classification["models"]:
            tag = " [DEPLOYED]" if m["is_deployed"] else ""
            print(f"  {m['name']:30s} Acc={m['cv_accuracy']:6.2f}% (±{m['cv_std']:.2f}%)  Macro-F1={m['macro_f1']:6.2f}%  Time={m['eval_time_sec']:.2f}s{tag}")
        print(f"\nPCA: PC1={pca_info['pc1_variance_pct']}%, PC2={pca_info['pc2_variance_pct']}%, 90% var in {pca_info['pcs_for_90_pct']} PCs, 95% var in {pca_info['pcs_for_95_pct']} PCs")
        print(f"K-Means (k=5): Silhouette={clustering['kmeans_k5']['silhouette']}, ARI={clustering['kmeans_k5']['ari']}, NMI={clustering['kmeans_k5']['nmi']}, Purity={clustering['kmeans_k5']['purity_pct']}%")
        print(f"Hierarchical (k=5, n=1000): Silhouette={clustering['hierarchical_k5']['silhouette']}, ARI={clustering['hierarchical_k5']['ari']}, Purity={clustering['hierarchical_k5']['purity_pct']}%")
        print(f"Apriori: {apriori['frequent_itemsets_total']} frequent itemsets, {apriori['class_rules_total']} class rules, {apriori['feature_rules_total']} feature rules")
        print(f"Isolation Forest: {anomalies['total_anomalies']} anomalies ({anomalies['anomaly_rate_pct']}%)")

    return report


def load_data_mining_report():
    """Loads precomputed JSON report (fast path for Vercel & production)."""
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


if __name__ == "__main__":
    run_full_data_mining_pipeline(save_json=True)
