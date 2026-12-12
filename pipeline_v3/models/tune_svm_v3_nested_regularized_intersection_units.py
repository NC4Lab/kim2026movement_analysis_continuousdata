"""
tune_svm_v3_nested_regularized_intersection_units.py
Nested LOPO-CV SVM tuning for pipeline V3

Unlike V2's tune_svm.py (single-pass grid search: hyperparameters picked
using aggregate performance across ALL held-out folds, then that same
performance reported as the result), this script uses proper nested
LOPO-CV to avoid data leakage:

    Outer loop: 54 folds, one held-out participant each.
    Inner loop: for each outer fold, run LOPO-CV using ONLY the 53
        training participants to select the best (C, gamma) from the grid.
    The inner-loop-selected hyperparameters are then used to fit a model
    on all 53 training participants, evaluated once on the held-out
    participant.

All input paths come from pipeline_v3/dataset.py. Do not add path literals here.
Both inner and outer SVCs are seeded (random_state=42), so this result is
deterministic across runs.

This means V3's tuned SVM result is NOT directly comparable to V2's
77.4% BA figure, since V2's approach has a leakage caveat that this one
does not. See V3_LOG.md for full discussion. A V2 rerun with this same
nested approach is a possible follow-up for apples-to-apples comparison.

Grid matches V2's tune_svm.py exactly for consistency:
    C values:     [1, 10, 50, 100, 200]
    gamma values: [0.00001, 0.0001, 0.001, 0.01, 0.1, "scale"]

Degenerate inner-loop results (AUC < 0.5, or unscorable AUC) are
excluded from best selection, matching V2's convention.

Usage:
    python3 pipeline_v3/models/tune_svm_v3_nested_regularized_intersection_units.py

Run from the repository root.
"""

import os
import sys
import time
import itertools
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "pipeline_v2", "models"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "pipeline_v3"))
from utils import compute_metrics, save_results
import dataset
from provenance import build_provenance

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FEATURES_PATH = dataset.FEATURES_PATH
PARTICIPANTS_PATH = dataset.PARTICIPANTS_PATH

# Cutoff sourced from dataset.py (single source of truth). Override for the
# sensitivity arm without editing code:  VR_TRIAL_CUTOFF=10 python3 <script>
EARLY_TRIAL_CUTOFF = int(os.environ.get("VR_TRIAL_CUTOFF", dataset.TRIAL_NUMBER_MAX))
NON_FEATURE_COLS = ["participant_id", "trial_number", "difficulty"]

# locate_start_duration_s is dropped: timestamp_touchCone and
# timestamp_locateStart are logged as identical, so phase_duration()
# returns None: the feature is NaN in 857/864 trials (99.2%) at cutoff
# 16 on the N=54 intersection sample, and the participant mean is
# undefined for 47/54. Literal zero count is 0. The earlier "~91% of
# trials, 53/54 participants" figure was from the N=58 inclusive
# sample and is superseded. See V3_LOG.md.
EXCLUDED_FEATURES = ["locate_start_duration_s"]

C_VALUES = [1, 10, 50, 100, 200]
GAMMA_VALUES = [0.00001, 0.0001, 0.001, 0.01, 0.1, "scale"]

FIXED_PARAMS = {
    "kernel": "rbf",
    "class_weight": "balanced",
    "probability": True,
}


def load_and_aggregate():
    df = pd.read_csv(FEATURES_PATH)
    df = df[df["trial_number"] <= EARLY_TRIAL_CUTOFF]

    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS and c not in EXCLUDED_FEATURES]
    agg = df.groupby("participant_id")[feature_cols].mean().reset_index()

    plist = pd.read_csv(PARTICIPANTS_PATH)
    dataset_prov = dataset.verify(plist)

    merged = agg.merge(
        plist[["subject_id", "age_group"]],
        left_on="participant_id",
        right_on="subject_id",
        how="inner",
    )

    if len(merged) != len(agg):
        missing = set(agg["participant_id"]) - set(merged["participant_id"])
        print(f"WARNING: {len(agg) - len(merged)} participants dropped in merge: {missing}")

    merged["label"] = (merged["age_group"] == "Older").astype(int)

    X = merged[feature_cols].to_numpy(dtype=float)
    y = merged["label"].to_numpy()
    participant_ids = merged["participant_id"].to_numpy()

    return X, y, participant_ids, feature_cols, dataset_prov


def inner_lopo_bal_acc(X_train, y_train, train_ids, C, gamma):
    """
    Run LOPO-CV using only the given training set (already excludes the
    outer held-out participant) to evaluate one (C, gamma) combination.
    Returns (balanced_accuracy, auc) for this combination. auc may be
    None if a fold's inner test sample can't be scored (single-class
    edge case), handled by the caller.
    """
    n = len(y_train)
    labels, predictions, probabilities = [], [], []

    for i in range(n):
        inner_train_mask = np.ones(n, dtype=bool)
        inner_train_mask[i] = False

        X_inner_train = X_train[inner_train_mask]
        X_inner_test = X_train[i : i + 1]
        y_inner_train = y_train[inner_train_mask]
        y_inner_test = y_train[i]

        scaler = StandardScaler()
        X_inner_train_scaled = scaler.fit_transform(X_inner_train)
        X_inner_test_scaled = scaler.transform(X_inner_test)

        clf = SVC(C=C, gamma=gamma, random_state=42, **FIXED_PARAMS)
        clf.fit(X_inner_train_scaled, y_inner_train)

        older_idx = list(clf.classes_).index(1)
        pred = clf.predict(X_inner_test_scaled)[0]
        prob_older = clf.predict_proba(X_inner_test_scaled)[0][older_idx]

        labels.append(int(y_inner_test))
        predictions.append(int(pred))
        probabilities.append(float(prob_older))

    metrics = compute_metrics(labels, predictions, probabilities)
    return metrics["balanced_accuracy"], metrics["auc"]


def select_best_hyperparams(X_train, y_train, train_ids):
    """
    Grid search over C_VALUES x GAMMA_VALUES using inner LOPO-CV on the
    training set only. Among combinations within MARGIN of the best inner
    balanced accuracy, picks the one closest to the untuned default
    (C=1.0, gamma='scale') rather than the single best, to reduce
    overfitting to inner-fold noise at small N. See V3_LOG.md, Aug 2026,
    "Tuned SVM inversion at 55 cutoff" for rationale.
    """
    MARGIN = 0.02  # balanced accuracy tolerance for "practically tied"

    results = []
    for C, gamma in itertools.product(C_VALUES, GAMMA_VALUES):
        bal_acc, auc = inner_lopo_bal_acc(X_train, y_train, train_ids, C, gamma)
        results.append((C, gamma, bal_acc, auc))

    valid = [r for r in results if r[3] is not None and r[3] >= 0.5]
    if not valid:
        # fall back to best overall if everything is degenerate or AUC
        # was unscorable (e.g. single-class fold) for this outer fold
        valid = results

    best_bal_acc = max(r[2] for r in valid)
    tied = [r for r in valid if r[2] >= best_bal_acc - MARGIN]

    # Among practically-tied combos, prefer the one closest to default
    # C=1.0 on a log scale (proxy for "least aggressive tuning")
    tied.sort(key=lambda r: abs(np.log10(r[0]) - np.log10(1.0)))
    best = tied[0]
    return best[0], best[1]


def main():
    X, y, participant_ids, feature_cols, dataset_prov = load_and_aggregate()
    n = len(y)

    print(f"Loaded {n} participants, {X.shape[1]} features")
    print(f"Label distribution: young={int(np.sum(y == 0))}, old={int(np.sum(y == 1))}")
    print(f"Grid: {len(C_VALUES)} C values x {len(GAMMA_VALUES)} gamma values = {len(C_VALUES) * len(GAMMA_VALUES)} combinations")
    print(f"Nested LOPO: {n} outer folds x {n - 1} inner folds x {len(C_VALUES) * len(GAMMA_VALUES)} combos each")
    print()

    all_true, all_pred, all_proba = [], [], []
    per_fold = []
    chosen_params_per_fold = []

    t_start = time.time()

    for i in range(n):
        held_out = participant_ids[i]
        outer_train_mask = np.ones(n, dtype=bool)
        outer_train_mask[i] = False

        X_train, X_test = X[outer_train_mask], X[i : i + 1]
        y_train, y_test = y[outer_train_mask], y[i]
        train_ids = participant_ids[outer_train_mask]

        t0 = time.time()
        best_C, best_gamma = select_best_hyperparams(X_train, y_train, train_ids)
        inner_elapsed = time.time() - t0

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        clf = SVC(C=best_C, gamma=best_gamma, random_state=42, **FIXED_PARAMS)
        clf.fit(X_train_scaled, y_train)

        older_idx = list(clf.classes_).index(1)
        pred = clf.predict(X_test_scaled)[0]
        prob_older = clf.predict_proba(X_test_scaled)[0][older_idx]

        all_true.append(int(y_test))
        all_pred.append(int(pred))
        all_proba.append(float(prob_older))
        chosen_params_per_fold.append({"C": best_C, "gamma": str(best_gamma)})

        per_fold.append({
            "participant_id": int(held_out),
            "true": int(y_test),
            "pred": int(pred),
            "probability": float(prob_older),
            "chosen_C": best_C,
            "chosen_gamma": str(best_gamma),
        })

        print(f"Fold {i+1}/{n}: held out {held_out} | chosen C={best_C}, gamma={best_gamma} | inner search: {inner_elapsed:.1f}s", flush=True)

    total_elapsed = time.time() - t_start
    print(f"\\nTotal time: {total_elapsed/60:.1f} min")

    lopo_output = {
        "labels": all_true,
        "predictions": all_pred,
        "probabilities": all_proba,
        "per_fold": per_fold,
    }
    metrics = compute_metrics(all_true, all_pred, all_proba)

    from collections import Counter
    param_counter = Counter((p["C"], p["gamma"]) for p in chosen_params_per_fold)
    most_common_params = param_counter.most_common(5)

    model_params = {
        "kernel": "rbf",
        "class_weight": "balanced",
        "early_trial_cutoff": EARLY_TRIAL_CUTOFF,
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "tuning_method": "nested_lopo_cv",
        "grid_C": C_VALUES,
        "grid_gamma": GAMMA_VALUES,
        "most_common_chosen_params": [{"C": c, "gamma": g, "count": ct} for (c, g), ct in most_common_params],
        "provenance": build_provenance(__file__, dataset_prov),
    }

    save_results(
        track="handcrafted_features_v3_intersection",
        model_name=dataset.model_name_for_cutoff("SVM_tuned_nested_regularized",
                                                 EARLY_TRIAL_CUTOFF),
        lopo_output=lopo_output,
        metrics=metrics,
        model_params=model_params,
    )

    print("\\nMost common (C, gamma) chosen across outer folds:")
    for (c, g), count in most_common_params:
        print(f"  C={c}, gamma={g}: chosen in {count}/{n} folds")


if __name__ == "__main__":
    main()
