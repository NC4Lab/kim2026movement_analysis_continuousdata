"""
matched_threshold_arms_v3_tsfix.py

Scores the two component arms (tuned SVM, ROCKET tsfix) at three operating
points so the model comparison in the manuscript can be made at matched
thresholds. Addresses reviewer comments MM4 and MM24.

Background. The fusion model's balanced accuracy is computed at a per-fold
leave-one-out Youden threshold, while the component arms' balanced accuracies
in results.json come from clf.predict(), i.e. the sign of the decision
function. The permutation script scores the arms differently again, at a fixed
>= 0.5. Part of the reported fusion advantage is therefore a threshold-
selection advantage rather than a representational one, and the BA column of
the model comparison is unmatched. AUC is threshold-independent and unaffected.

This script refits nothing. It reads the saved per-fold probabilities from the
two canonical results.json files and rescores them at:

    1. stored predicted label (decision-function sign) -- reproduces the
       currently reported BA and is asserted against the stored metrics
    2. fixed threshold of 0.5 -- what the manuscript currently claims
    3. per-fold leave-one-out Youden threshold -- matched to fusion

youden_threshold is imported from pipeline_v3/thresholds.py, which holds the
same rule the fusion model uses (originally late_fusion_v3_tsfix_prov.py,
not included in this repository), so the arms are scored by the identical
procedure.

Outputs:
    results/threshold_matched_arms_v3_tsfix/results.csv
    results/threshold_matched_arms_v3_tsfix/summary.txt
    results/threshold_matched_arms_v3_tsfix/provenance.json

Usage:
    conda run -n nc4_v2 --no-capture-output python3 -u \
        pipeline_v3/analysis/matched_threshold_arms_v3_tsfix.py

Run from repo root.
"""

import os
import sys
import csv
import json
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, confusion_matrix

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "pipeline_v3"))

import dataset
from provenance import build_provenance
from thresholds import youden_threshold

TRIAL_CUTOFF = dataset.TRIAL_NUMBER_MAX
OUT_NAME = "threshold_matched_arms_v3_tsfix"

ARM_PATHS = {
    "SVM_tuned": os.path.join(
        REPO_ROOT, "results", "handcrafted_features_v3_intersection",
        dataset.model_name_for_cutoff("SVM_tuned_nested_regularized", TRIAL_CUTOFF),
        "results.json"),
    "ROCKET": os.path.join(
        REPO_ROOT, "results", "raw_timeseries_v3_intersection",
        dataset.model_name_for_cutoff("ROCKET_tsfix", TRIAL_CUTOFF),
        "results.json"),
}

FUSION_SUMMARY = os.path.join(
    REPO_ROOT, "results", "fusion_v3_intersection_units",
    dataset.model_name_for_cutoff("ROCKET_SVM_nested_threshold_tsfix", TRIAL_CUTOFF),
    "summary.txt")


def load_arm(path):
    with open(path) as f:
        data = json.load(f)
    pf = sorted(data["per_fold"], key=lambda r: int(r["participant_id"]))
    pids = np.array([int(r["participant_id"]) for r in pf])
    y = np.array([int(r["true"]) for r in pf])
    pred = np.array([int(r["pred"]) for r in pf])
    prob = np.array([float(r["probability"]) for r in pf])
    return pids, y, pred, prob, data["metrics"]


def scores(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "ba": balanced_accuracy_score(y, pred),
        "sens": tp / (tp + fn) if (tp + fn) else float("nan"),
        "spec": tn / (tn + fp) if (tn + fp) else float("nan"),
        "young_correct": int(tn),
        "older_correct": int(tp),
        "auc": roc_auc_score(y, prob),
    }


def loo_youden_preds(y, prob):
    n = len(y)
    preds = np.zeros(n, dtype=int)
    thresholds = np.zeros(n)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        t = youden_threshold(y[mask], prob[mask])
        thresholds[i] = t
        preds[i] = int(prob[i] >= t)
    return preds, thresholds


def main():
    plist = pd.read_csv(dataset.PARTICIPANTS_PATH)
    dataset_prov = dataset.verify(plist)

    out_dir = os.path.join(dataset.RESULTS_DIR, OUT_NAME) \
        if os.path.isabs(str(dataset.RESULTS_DIR)) \
        else os.path.join(REPO_ROOT, "results", OUT_NAME)
    os.makedirs(out_dir, exist_ok=True)

    lines = []
    rows = []
    ref_y = None

    for arm, path in ARM_PATHS.items():
        pids, y, pred, prob, stored = load_arm(path)

        assert len(y) == dataset.EXPECTED_N, \
            f"{arm}: {len(y)} participants, expected {dataset.EXPECTED_N}"
        if ref_y is None:
            ref_pids, ref_y = pids, y
        else:
            assert np.array_equal(pids, ref_pids), f"{arm}: participant order differs"
            assert np.array_equal(y, ref_y), f"{arm}: true labels differ"

        s_pred = scores(y, pred, prob)
        s_half = scores(y, (prob >= 0.5).astype(int), prob)
        yj_pred, yj_thr = loo_youden_preds(y, prob)
        s_yj = scores(y, yj_pred, prob)

        assert abs(s_pred["ba"] - stored["balanced_accuracy"]) < 1e-9, \
            f"{arm}: recomputed BA {s_pred['ba']} != stored {stored['balanced_accuracy']}"
        assert abs(s_pred["auc"] - stored["auc"]) < 1e-9, \
            f"{arm}: recomputed AUC {s_pred['auc']} != stored {stored['auc']}"

        lines.append(f"=== {arm} ===")
        lines.append(f"  source: {os.path.relpath(path, REPO_ROOT)}")
        for label, s in (("decision function (stored pred)", s_pred),
                         ("fixed 0.5", s_half),
                         ("per-fold LOO Youden", s_yj)):
            lines.append(
                f"  {label:<32} BA {s['ba']*100:6.2f}%  sens {s['sens']:.3f}  "
                f"spec {s['spec']:.3f}  young {s['young_correct']}/33  "
                f"older {s['older_correct']}/21  AUC {s['auc']:.4f}")
        lines.append(
            f"  Youden thresholds across folds: min {yj_thr.min():.4f}  "
            f"median {np.median(yj_thr):.4f}  max {yj_thr.max():.4f}  "
            f"range {yj_thr.max() - yj_thr.min():.4f}")
        lines.append(
            f"  disagreement, stored pred vs prob >= 0.5: "
            f"{int((pred != (prob >= 0.5).astype(int)).sum())}/{len(y)}")
        lines.append("")

        for i, pid in enumerate(pids):
            rows.append({
                "arm": arm, "participant_id": int(pid), "true": int(y[i]),
                "probability": float(prob[i]),
                "pred_decision_function": int(pred[i]),
                "pred_fixed_050": int(prob[i] >= 0.5),
                "pred_loo_youden": int(yj_pred[i]),
                "loo_youden_threshold": float(yj_thr[i]),
            })

    lines.append("=== fusion, for reference (unchanged, from its own run) ===")
    try:
        with open(FUSION_SUMMARY) as f:
            for ln in f.read().splitlines():
                lines.append("  " + ln)
    except OSError as e:
        lines.append(f"  could not read {FUSION_SUMMARY}: {e}")

    with open(os.path.join(out_dir, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(text + "\n")

    with open(os.path.join(out_dir, "provenance.json"), "w") as f:
        json.dump(build_provenance(__file__, dataset_prov), f, indent=2)

    print(text)
    print(f"\nWritten to {os.path.relpath(out_dir, REPO_ROOT)}")


if __name__ == "__main__":
    main()
