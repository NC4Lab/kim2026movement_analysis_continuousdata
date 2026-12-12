"""
STRING-LABEL SIBLING of permutation_test_fusion_v3_tsfix.py (Sep 2026).

The tsfix permutation script fits the ROCKET arm's SVC on integer labels
(0/1), while the canonical headline script rocket_v3_intersection_tsfix.py
fits that arm on string labels ('Older'/'Young'). classes_ sorts
alphabetically, so the internal positive class is Older under strings and
Young under ints. This is NOT a label swap: both scripts select the Older
column correctly. But libsvm's Platt calibration is prior-corrected from the
positive/negative counts, and with 33 Young / 21 Older plus
class_weight='balanced' the sigmoid fit is not symmetric under a class-order
flip. The int-label ROCKET arm therefore differs from the canonical one on
all 54 participants (max 0.054020), pulling the observed fusion statistic to
76.62% against a canonical 79.65%.

diag_rocket_gap_label_dtype.py confirmed that fitting on strings against this
same cache reproduces the canonical per-participant probabilities exactly
(54/54, max diff 0.000000). The cache is label-independent, so it is REUSED
here rather than rebuilt.

Changes from the parent:
  1. rocket_probs() maps 1 -> 'Older', 0 -> 'Young' before clf.fit and selects
     the 'Older' column. The tuned SVM arm stays on ints: it already matches
     canonical, and converting it would reintroduce the same asymmetry there.
  2. OUT_DIR namespaced to fusion_tsfix_strlabel/ so this run cannot resume
     from the int-label checkpoint and mix two nulls into one file.
  3. An assert on the observed statistic against the canonical 79.65%, so a
     drifted baseline halts the run rather than quietly producing a
     200-permutation null around the wrong model.

All 200 permutations are rerun from scratch. The parent's p = 0.00995 is
superseded and not citable.
"""

"""
TSFIX SIBLING of permutation_test_fusion_v3_intersection_units.py (Sep 2026).

The parent permutation test built its ROCKET cache with follow[:, :14], which
KEPT column 0 (absolute Unix epoch timestamp) as a model channel. Session date
is confounded with age group in this sample, so the parent null was built on
contaminated channels and its p-value does not apply to the corrected models.

This sibling slices [:, 1:15], writes to results/permutation_tests_v3/
fusion_tsfix/, and uses a separate ROCKET cache. The parent cache is NOT
reusable: it holds transforms of the contaminated channels.

Nothing else is changed.
"""

"""
pipeline_v3/analysis/permutation_test_fusion_v3_intersection_units.py

Permutation test for the V3 late-fusion headline (ROCKET + tuned SVM,
simple average, nested Youden threshold) on the locked N=54
intersection/units sample.

WHY THIS IS STILL A FULL PERMUTATION TEST
-----------------------------------------
Inside rocket_v3_intersection.py's LOPO loop, three steps are entirely
label-independent:
    - MiniRocketMultivariateVariable.fit()  (depends only on the training
      time series and the fold partition)
    - rocket.transform()                    (same)
    - StandardScaler.fit()/transform()      (same)
Only the final clf.fit(train_scaled, train_labels) touches labels.

So the ~19 minutes of ROCKET work per LOPO pass is identical across every
permutation and is computed ONCE and cached. Each permutation then refits
the label-dependent parts from scratch: 54 SVCs on the cached ROCKET
features, the full nested-LOPO tuned SVM (including hyperparameter
re-selection) on the handcrafted features, and the leave-one-fold-out
nested Youden fusion layer. The cached matrices are bit-for-bit what each
permutation would otherwise have recomputed, so this is not an
approximation of the null -- it is the same null, computed without
redundant work.

Hyperparameters are RE-SELECTED under each permuted label vector, so the
null accounts for the tuning procedure itself, not just the final fit.

CHECKPOINTING
-------------
Every completed permutation is appended to checkpoint.jsonl the moment it
finishes. On restart the script reads that file, skips the permutation
indices already present, and continues. Permutation i always uses seed
PERM_SEED_BASE + i, so a given index yields the same shuffle regardless
of what order things were run in or how many times the job was stopped.

This means the job is safe to interrupt: closing the laptop lid suspends
the process (macOS clamshell sleep; note that caffeinate does NOT prevent
lid-close sleep without an external display). Reopening resumes it, and
rerunning the command after a hard stop picks up from the last completed
permutation. Nothing is lost.

Report however many permutations completed by submission time. With B
completed permutations and E of them scoring >= the real score, the
p-value is (E + 1) / (B + 1).

Usage (foreground, to watch it):
    python3 pipeline_v3/analysis/permutation_test_fusion_v3_intersection_units.py

Usage (background, survives closing the terminal):
    caffeinate -dis nohup python3 -u \
        pipeline_v3/analysis/permutation_test_fusion_v3_intersection_units.py \
        > results/permutation_tests_v3/fusion_tsfix_strlabel/run.log 2>&1 &

Run from the repository root.
"""

import os
import sys
import json
import time
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score, roc_curve

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "pipeline_v2", "models"))
sys.path.insert(0, os.path.join(REPO_ROOT, "pipeline_v3"))
sys.path.insert(0, os.path.join(REPO_ROOT, "pipeline_v3", "models"))

import dataset
from provenance import build_provenance

# Reuse the committed model code rather than reimplementing it, so this
# cannot drift out of sync with the reported models.
from rocket_v3_intersection import (
    dedupe_frames, build_nested_df, aggregate_to_participant,
    CHANNEL_NAMES, TRIAL_CUTOFF,
)
from tune_svm_v3_nested_regularized_intersection_units import (
    load_and_aggregate as load_handcrafted,
    select_best_hyperparams,
    FIXED_PARAMS,
)

from sktime.transformations.panel.rocket import MiniRocketMultivariateVariable

N_PERMUTATIONS = 200
PERM_SEED_BASE = 10_000
EXPECTED_N = 54

# Int-to-string label map for the ROCKET arm only. 1 == Older throughout this
# pipeline; the parent asserts this implicitly via list(clf.classes_).index(1).
LABEL_STR = {1: "Older", 0: "Young"}

# Canonical headline fusion BA from rocket_v3_intersection_tsfix.py. 79.65%
# rounds from somewhere in [0.79645, 0.79655]; the tolerance is wide enough to
# absorb that and far tighter than the 0.03 discrepancy this sibling fixes.
CANONICAL_FUSION_BA = 0.7965
CANONICAL_TOL = 0.001

# Namespaced by cutoff. This script is checkpointed: a fixed OUT_DIR would make
# a run at a new cutoff RESUME from the previous cutoff's checkpoint.jsonl and
# silently mix permutations from two different data configurations into one null.
OUT_DIR = os.path.join(REPO_ROOT, "results", "permutation_tests_v3",
                       dataset.model_name_for_cutoff("fusion_tsfix_strlabel", TRIAL_CUTOFF))
# Also namespaced: the cache holds ROCKET transforms built from the trials
# retained at a given cutoff, so a fixed path would feed 10-trial features into
# a 16-trial run.
CACHE_PATH = os.path.join(
    REPO_ROOT, "pipeline_v3", "processed",
    dataset.model_name_for_cutoff("rocket_lopo_cache_intersection_units_tsfix",
                                  TRIAL_CUTOFF) + ".pkl")
CHECKPOINT_PATH = os.path.join(OUT_DIR, "checkpoint.jsonl")
REAL_SCORE_PATH = os.path.join(OUT_DIR, "real_score.json")
SUMMARY_PATH = os.path.join(OUT_DIR, "summary.json")

os.makedirs(OUT_DIR, exist_ok=True)


# ----------------------------------------------------------------------
# One-time ROCKET cache (label-independent)
# ----------------------------------------------------------------------

def build_rocket_cache():
    """
    Run the label-independent half of rocket_v3_intersection.py's LOPO loop
    once and cache the results: for each fold, the scaled participant-level
    ROCKET feature matrices for train and test, plus the participant id
    ordering needed to attach labels later.
    """
    print("Building ROCKET LOPO cache (one-time, ~19 min) ...", flush=True)
    t0 = time.time()

    with open(dataset.STAGE1B_PATH, "rb") as f:
        stage1b = pickle.load(f)

    participants_df = pd.read_csv(dataset.PARTICIPANTS_PATH)
    dataset_prov = dataset.verify(participants_df, inputs=["participants", "stage1b"])
    valid_ids = set(participants_df["subject_id"])

    trials = []
    for pid, trial_dict in stage1b.items():
        if pid not in valid_ids:
            continue
        for trial_num, trial_data in trial_dict.items():
            if trial_num > TRIAL_CUTOFF:
                continue
            follow_arr = trial_data["follow"][:, 1:15]  # TSFIX: col 0 is an absolute epoch timestamp, not a channel
            channels = dedupe_frames(follow_arr)
            if len(channels) == 0:
                continue
            trials.append({
                "participant_id": pid,
                "trial_number": trial_num,
                "channels": channels,
            })

    nested_X, meta = build_nested_df(trials)
    participant_ids = meta["participant_id"].values
    unique_pids = np.unique(participant_ids)

    assert len(unique_pids) == EXPECTED_N, (
        f"ROCKET side loaded {len(unique_pids)} participants, expected {EXPECTED_N}"
    )

    folds = []
    for i, held_out in enumerate(unique_pids):
        print(f"  cache fold {i+1}/{len(unique_pids)} (held out {held_out})", flush=True)
        train_mask = participant_ids != held_out
        test_mask = participant_ids == held_out

        rocket = MiniRocketMultivariateVariable(random_state=42)
        rocket.fit(nested_X.iloc[train_mask])

        train_feat = rocket.transform(nested_X.iloc[train_mask])
        test_feat = rocket.transform(nested_X.iloc[test_mask])

        train_agg = aggregate_to_participant(train_feat.values, participant_ids[train_mask])
        test_agg = aggregate_to_participant(test_feat.values, participant_ids[test_mask])

        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(train_agg.values).astype(np.float32)
        test_scaled = scaler.transform(test_agg.values).astype(np.float32)

        folds.append({
            "held_out": int(held_out),
            "train_pids": [int(p) for p in train_agg.index],
            "train_scaled": train_scaled,
            "test_scaled": test_scaled,
        })

    cache = {
        "folds": folds,
        "unique_pids": [int(p) for p in unique_pids],
        "dataset_prov": dataset_prov,
    }
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(cache, f, protocol=4)

    print(f"Cache built in {(time.time()-t0)/60:.1f} min -> {CACHE_PATH}\n", flush=True)
    return cache


def load_or_build_cache():
    if os.path.exists(CACHE_PATH):
        print(f"Loading existing ROCKET cache: {CACHE_PATH}", flush=True)
        with open(CACHE_PATH, "rb") as f:
            cache = pickle.load(f)
        assert len(cache["unique_pids"]) == EXPECTED_N, (
            f"Cache holds {len(cache['unique_pids'])} participants, expected {EXPECTED_N}. "
            f"Delete {CACHE_PATH} and rerun to rebuild."
        )
        return cache
    return build_rocket_cache()


# ----------------------------------------------------------------------
# Label-dependent halves, rerun per permutation
# ----------------------------------------------------------------------

def rocket_probs(cache, label_by_pid):
    """Refit only the SVC per fold on cached ROCKET features."""
    probs_by_pid = {}
    for fold in cache["folds"]:
        train_labels = [LABEL_STR[label_by_pid[p]] for p in fold["train_pids"]]
        clf = SVC(kernel="rbf", class_weight="balanced",
                  probability=True, random_state=42)
        clf.fit(fold["train_scaled"], train_labels)
        older_idx = list(clf.classes_).index("Older")
        proba = clf.predict_proba(fold["test_scaled"])[0][older_idx]
        probs_by_pid[fold["held_out"]] = float(proba)
    return probs_by_pid


def tuned_svm_probs(X, participant_ids, label_by_pid):
    """
    Full nested-LOPO tuned SVM under the given labels, including
    hyperparameter re-selection inside each outer fold.
    """
    n = len(participant_ids)
    y = np.array([label_by_pid[int(p)] for p in participant_ids])
    probs_by_pid = {}

    for i in range(n):
        held_out = int(participant_ids[i])
        outer_train_mask = np.ones(n, dtype=bool)
        outer_train_mask[i] = False

        X_train, X_test = X[outer_train_mask], X[i:i + 1]
        y_train = y[outer_train_mask]
        train_ids = participant_ids[outer_train_mask]

        best_C, best_gamma = select_best_hyperparams(X_train, y_train, train_ids)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        clf = SVC(C=best_C, gamma=best_gamma, random_state=42, **FIXED_PARAMS)
        clf.fit(X_train_scaled, y_train)
        older_idx = list(clf.classes_).index(1)
        probs_by_pid[held_out] = float(clf.predict_proba(X_test_scaled)[0][older_idx])

    return probs_by_pid


def youden_threshold(true_labels, probs):
    fpr, tpr, thresholds = roc_curve(true_labels, probs)
    j = tpr + (1 - fpr) - 1
    return float(thresholds[np.argmax(j)])


def fusion_ba(pids, label_by_pid, rocket_p, svm_p):
    """
    Simple-average fusion with the leave-one-fold-out nested Youden
    threshold. This string-label sibling reproduces the canonical statistic
    exactly: 0.7965367965367965 here, and the identical float in
    pipeline_v3/models/fusion/late_fusion_v3_tsfix_prov.py (git 656d30f),
    confirmed against that run results.csv (TN=29 FP=4 FN=6 TP=15).

    RESOLVED. The int-label parent (permutation_test_fusion_v3_tsfix.py)
    reported 76.62% BA against canonical 79.65%. Cause was SVC fitted on
    integer labels 0/1 while the canonical path fits on the strings
    Older/Young, producing Platt calibration asymmetry under class-order
    flip. Confirmed by diag_rocket_gap_label_dtype.py: str vs canonical max
    diff 0.0 across 54/54 participants, int vs canonical max diff 0.054. A
    float32 precision hypothesis was tested and refuted separately: cached
    features are float32 either way because MiniRocket emits float32, and a
    run with the cast removed reproduced the int-label 76.62% exactly.
    See V3_LOG.md.
    """
    true_labels = np.array([label_by_pid[p] for p in pids])
    fused = np.array([(rocket_p[p] + svm_p[p]) / 2.0 for p in pids])

    n = len(pids)
    preds = np.zeros(n, dtype=int)
    for i in range(n):
        others = np.ones(n, dtype=bool)
        others[i] = False
        thresh = youden_threshold(true_labels[others], fused[others])
        preds[i] = int(fused[i] >= thresh)

    return balanced_accuracy_score(true_labels, preds)


def score_once(cache, X_hc, pids_hc, pids, label_by_pid):
    rocket_p = rocket_probs(cache, label_by_pid)
    svm_p = tuned_svm_probs(X_hc, pids_hc, label_by_pid)
    ba_fusion = fusion_ba(pids, label_by_pid, rocket_p, svm_p)

    true_labels = [label_by_pid[p] for p in pids]
    ba_rocket = balanced_accuracy_score(
        true_labels, [int(rocket_p[p] >= 0.5) for p in pids])
    ba_svm = balanced_accuracy_score(
        true_labels, [int(svm_p[p] >= 0.5) for p in pids])
    return ba_fusion, ba_rocket, ba_svm


# ----------------------------------------------------------------------
# Checkpoint helpers
# ----------------------------------------------------------------------

def read_checkpoint():
    done = {}
    if not os.path.exists(CHECKPOINT_PATH):
        return done
    with open(CHECKPOINT_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # a partially written final line from a hard kill; ignore it
                continue
            done[rec["permutation"]] = rec
    return done


def append_checkpoint(rec):
    with open(CHECKPOINT_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_summary(real_ba, done):
    null_bas = np.array([r["null_ba_fusion"] for r in done.values()])
    B = len(null_bas)
    if B == 0:
        return None
    E = int(np.sum(null_bas >= real_ba))
    p_value = (E + 1) / (B + 1)
    summary = {
        "real_ba_fusion": real_ba,
        "n_permutations_completed": B,
        "n_permutations_target": N_PERMUTATIONS,
        "n_exceedances": E,
        "p_value": p_value,
        "p_value_formula": "(E + 1) / (B + 1)",
        "null_mean": float(null_bas.mean()),
        "null_std": float(null_bas.std()),
        "null_max": float(null_bas.max()),
        "min_achievable_p_at_this_B": 1 / (B + 1),
    }
    with open(SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


# ----------------------------------------------------------------------

def main():
    cache = load_or_build_cache()
    pids = [int(p) for p in cache["unique_pids"]]

    X_hc, y_hc, pids_hc, feature_cols, _ = load_handcrafted()
    pids_hc = np.array([int(p) for p in pids_hc])

    assert len(pids_hc) == EXPECTED_N, (
        f"Handcrafted side loaded {len(pids_hc)} participants, expected {EXPECTED_N}")
    assert set(pids_hc) == set(pids), (
        "Participant sets differ between the ROCKET and handcrafted pipelines")

    true_label_by_pid = {int(p): int(l) for p, l in zip(pids_hc, y_hc)}

    # --- real score (computed once, cached) ---
    if os.path.exists(REAL_SCORE_PATH):
        with open(REAL_SCORE_PATH) as f:
            real = json.load(f)
        print(f"Real fusion BA (cached): {real['real_ba_fusion']*100:.2f}%\n", flush=True)
    else:
        print("Computing real (unpermuted) score ...", flush=True)
        t0 = time.time()
        ba_f, ba_r, ba_s = score_once(cache, X_hc, pids_hc, pids, true_label_by_pid)
        real = {
            "real_ba_fusion": ba_f,
            "real_ba_rocket": ba_r,
            "real_ba_svm": ba_s,
            "seconds": time.time() - t0,
            "provenance": build_provenance(__file__, cache["dataset_prov"]),
        }
        with open(REAL_SCORE_PATH, "w") as f:
            json.dump(real, f, indent=2)
        print(f"  fusion {ba_f*100:.2f}% | rocket {ba_r*100:.2f}% | svm {ba_s*100:.2f}%")
        print(f"  took {time.time()-t0:.0f}s\n", flush=True)

    real_ba = real["real_ba_fusion"]

    assert abs(real_ba - CANONICAL_FUSION_BA) < CANONICAL_TOL, (
        f"Observed fusion BA {real_ba*100:.2f}% does not match the canonical "
        f"headline {CANONICAL_FUSION_BA*100:.2f}%. The string-label fix has not "
        f"reproduced the reported model, so the null built here would not apply "
        f"to it. Halting before any permutations are spent.")

    # --- permutations, resuming from checkpoint ---
    done = read_checkpoint()
    todo = [i for i in range(N_PERMUTATIONS) if i not in done]
    print(f"Checkpoint: {len(done)} done, {len(todo)} remaining "
          f"(target {N_PERMUTATIONS})", flush=True)
    if done:
        s = write_summary(real_ba, done)
        print(f"  current p-value: {s['p_value']:.4f} "
              f"({s['n_exceedances']} exceedances of {s['n_permutations_completed']})\n",
              flush=True)

    t_start = time.time()
    for count, i in enumerate(todo, start=1):
        rng = np.random.default_rng(PERM_SEED_BASE + i)
        shuffled = rng.permutation(np.array([true_label_by_pid[p] for p in pids]))
        perm_label_by_pid = {p: int(l) for p, l in zip(pids, shuffled)}

        t0 = time.time()
        ba_f, ba_r, ba_s = score_once(cache, X_hc, pids_hc, pids, perm_label_by_pid)
        elapsed = time.time() - t0

        append_checkpoint({
            "permutation": i,
            "seed": PERM_SEED_BASE + i,
            "null_ba_fusion": ba_f,
            "null_ba_rocket": ba_r,
            "null_ba_svm": ba_s,
            "seconds": elapsed,
        })
        done[i] = {"null_ba_fusion": ba_f}
        summary = write_summary(real_ba, done)

        per = (time.time() - t_start) / count
        remaining = per * (len(todo) - count)
        print(f"[perm {i:>3}] null fusion BA {ba_f*100:5.2f}% | "
              f"{elapsed:5.0f}s | done {len(done)}/{N_PERMUTATIONS} | "
              f"p={summary['p_value']:.4f} | ETA {remaining/3600:.1f}h", flush=True)

    summary = write_summary(real_ba, done)
    print(f"\n{'='*62}")
    print("  PERMUTATION TEST -- V3 late fusion (ROCKET + tuned SVM)")
    print(f"{'='*62}")
    print(f"  Real fusion BA      : {real_ba*100:.2f}%")
    print(f"  Permutations done   : {summary['n_permutations_completed']}")
    print(f"  Null mean           : {summary['null_mean']*100:.2f}%")
    print(f"  Null std            : {summary['null_std']*100:.2f}%")
    print(f"  Null max            : {summary['null_max']*100:.2f}%")
    print(f"  Exceedances         : {summary['n_exceedances']}")
    print(f"  p-value             : {summary['p_value']:.4f}")
    print(f"{'='*62}")
    print(f"\nSaved: {SUMMARY_PATH}")
    print(f"Saved: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
