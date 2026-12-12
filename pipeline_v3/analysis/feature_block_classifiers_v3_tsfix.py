"""
Feature-block classifiers: trajectory-only vs spatial-error-only vs full 28.

Addresses Manu's objection that the SVM arm is described as "kinematic" when
8 of its 28 features are spatial-error features derived from the pointing
responses (event data), not from movement.

Three arms, identical nested LOPO-CV, identical grid, identical per-fold
scaling. Only the feature subset varies:

    full  : all 28 modelled features          (published arm)
    traj  : 20 trajectory-derived features
    error : 8 spatial-error features

Scoring matches Table 5: labels come from a leave-one-out Youden threshold
derived from the other 53 participants' held-out probabilities, the same rule
matched_threshold_arms_v3_tsfix.py applies. AUC is threshold-free.

GUARD: the full arm must reproduce the published BA 0.7338 / AUC 0.7720 or the
script halts. If that assert fires, the subset arms are not trustworthy either.

Imports the canonical tuning module rather than reimplementing it, so the
feature subsets are the only difference.
"""

import os
import sys
import json
import time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "pipeline_v3"))
sys.path.insert(0, os.path.join(REPO, "pipeline_v3", "models"))

import dataset
import tune_svm_v3_nested_regularized_intersection_units as canon

PUBLISHED_FULL_BA = 0.7338
PUBLISHED_FULL_AUC = 0.7720
TOL = 0.0005

ERROR_FEATURES = [
    "error_distance_start", "error_angle_start",
    "error_distance_lighthouse", "error_angle_lighthouse",
    "error_distance_cabin", "error_angle_cabin",
    "mean_distance_error", "mean_angle_error",
]

OUT_DIR = os.path.join(REPO, "results", "feature_block_v3_tsfix")


def youden_loo_labels(y, proba):
    """Label each participant at a threshold fit on the other 53.

    Same rule as the published arms: for participant i, sweep candidate
    thresholds over the other 53 held-out probabilities, take the one
    maximising sensitivity + specificity - 1, apply it to i.
    """
    y = np.asarray(y)
    proba = np.asarray(proba, dtype=float)
    n = len(y)
    labels = np.zeros(n, dtype=int)
    thresholds_used = []

    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        yt, pt = y[mask], proba[mask]

        best_t, best_j = 0.5, -np.inf
        for t in np.unique(pt):
            pred = (pt >= t).astype(int)
            tp = np.sum((pred == 1) & (yt == 1))
            fn = np.sum((pred == 0) & (yt == 1))
            tn = np.sum((pred == 0) & (yt == 0))
            fp = np.sum((pred == 1) & (yt == 0))
            sens = tp / (tp + fn) if (tp + fn) else 0.0
            spec = tn / (tn + fp) if (tn + fp) else 0.0
            j = sens + spec - 1.0
            if j > best_j:
                best_j, best_t = j, float(t)

        labels[i] = int(proba[i] >= best_t)
        thresholds_used.append(best_t)

    return labels, thresholds_used


def score(y, labels, proba):
    y = np.asarray(y)
    labels = np.asarray(labels)
    tp = int(np.sum((labels == 1) & (y == 1)))
    fn = int(np.sum((labels == 0) & (y == 1)))
    tn = int(np.sum((labels == 0) & (y == 0)))
    fp = int(np.sum((labels == 1) & (y == 0)))
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0

    order = np.argsort(proba)
    ranks = np.empty(len(proba), dtype=float)
    sp = np.asarray(proba, dtype=float)[order]
    r = np.arange(1, len(proba) + 1, dtype=float)
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        r[i:j + 1] = (i + 1 + j + 1) / 2.0
        i = j + 1
    ranks[order] = r
    n_pos = int(np.sum(np.asarray(y) == 1))
    n_neg = len(y) - n_pos
    auc = (np.sum(ranks[np.asarray(y) == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    return {
        "balanced_accuracy": (sens + spec) / 2.0,
        "auc": float(auc),
        "sensitivity": sens,
        "specificity": spec,
        "older_correct": tp,
        "older_total": tp + fn,
        "younger_correct": tn,
        "younger_total": tn + fp,
    }


def run_arm(X, y, participant_ids, name):
    n = len(y)
    proba = []
    chosen = []
    t_start = time.time()

    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        X_train, X_test = X[mask], X[i:i + 1]
        y_train = y[mask]
        train_ids = participant_ids[mask]

        best_C, best_gamma = canon.select_best_hyperparams(X_train, y_train, train_ids)

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        clf = SVC(C=best_C, gamma=best_gamma, random_state=42, **canon.FIXED_PARAMS)
        clf.fit(X_train_s, y_train)
        older_idx = list(clf.classes_).index(1)
        proba.append(float(clf.predict_proba(X_test_s)[0][older_idx]))
        chosen.append({"C": best_C, "gamma": str(best_gamma)})

        print(f"  [{name}] fold {i+1}/{n} held out {participant_ids[i]} "
              f"C={best_C} gamma={best_gamma}", flush=True)

    print(f"  [{name}] done in {(time.time() - t_start)/60:.1f} min", flush=True)
    return proba, chosen


def main():
    X_all, y, participant_ids, feature_cols, dataset_prov = canon.load_and_aggregate()

    missing = [c for c in ERROR_FEATURES if c not in feature_cols]
    if missing:
        raise SystemExit(f"HALT: spatial-error features absent from matrix: {missing}")

    traj_cols = [c for c in feature_cols if c not in ERROR_FEATURES]

    assert len(feature_cols) == 28, f"HALT: expected 28 modelled features, got {len(feature_cols)}"
    assert len(traj_cols) == 20, f"HALT: expected 20 trajectory features, got {len(traj_cols)}"
    assert len(ERROR_FEATURES) == 8

    idx = {c: k for k, c in enumerate(feature_cols)}
    arms = {
        "full": feature_cols,
        "traj": traj_cols,
        "error": ERROR_FEATURES,
    }

    print(f"N={len(y)} participants, younger={int(np.sum(y==0))}, older={int(np.sum(y==1))}")
    print(f"full={len(feature_cols)}  traj={len(traj_cols)}  error={len(ERROR_FEATURES)}")
    print()

    results = {}
    for name, cols in arms.items():
        print(f"=== arm: {name} ({len(cols)} features)")
        X = X_all[:, [idx[c] for c in cols]]
        proba, chosen = run_arm(X, y, participant_ids, name)
        labels, thresholds = youden_loo_labels(y, proba)
        m = score(y, labels, proba)
        results[name] = {
            "n_features": len(cols),
            "feature_cols": cols,
            "metrics": m,
            "probabilities": proba,
            "youden_labels": [int(v) for v in labels],
            "thresholds": thresholds,
            "chosen_params": chosen,
        }
        print(f"  BA={m['balanced_accuracy']:.4f} AUC={m['auc']:.4f} "
              f"sens={m['sensitivity']:.3f} spec={m['specificity']:.3f}")
        print()

    fm = results["full"]["metrics"]
    assert abs(fm["balanced_accuracy"] - PUBLISHED_FULL_BA) < TOL, (
        f"HALT: full arm BA {fm['balanced_accuracy']:.4f} does not reproduce "
        f"published {PUBLISHED_FULL_BA}. Subset arms are not trustworthy.")
    assert abs(fm["auc"] - PUBLISHED_FULL_AUC) < TOL, (
        f"HALT: full arm AUC {fm['auc']:.4f} does not reproduce "
        f"published {PUBLISHED_FULL_AUC}.")
    print("GUARD PASSED: full arm reproduces the published BA and AUC.")
    print()

    os.makedirs(OUT_DIR, exist_ok=True)
    payload = {
        "description": "Trajectory-only vs spatial-error-only vs full 28-feature SVM, matched nested LOPO and leave-one-out Youden scoring.",
        "labels": [int(v) for v in y],
        "participant_ids": [int(p) for p in participant_ids],
        "early_trial_cutoff": canon.EARLY_TRIAL_CUTOFF,
        "grid_C": canon.C_VALUES,
        "grid_gamma": canon.GAMMA_VALUES,
        "arms": results,
        "provenance": canon.build_provenance(__file__, dataset_prov),
    }
    out = os.path.join(OUT_DIR, "results.json")
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"{'arm':<8}{'n':>4}{'BA':>10}{'AUC':>8}{'sens':>8}{'spec':>8}")
    for name in ("full", "traj", "error"):
        m = results[name]["metrics"]
        print(f"{name:<8}{results[name]['n_features']:>4}"
              f"{m['balanced_accuracy']*100:>9.1f}%{m['auc']:>8.3f}"
              f"{m['sensitivity']:>8.3f}{m['specificity']:>8.3f}")
    print()
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
