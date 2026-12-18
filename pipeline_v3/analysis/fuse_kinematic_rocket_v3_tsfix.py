"""Late fusion of the kinematic-only (20 feature) SVM with MiniRocket.

Manu's 2026-10-12 ask. This is a RESCORE, not a refit. Both arms' per-participant
held-out calibrated probabilities are already persisted, so no model is fitted and
no hyperparameter is selected here.

Inputs
  results/feature_block_v3_tsfix/results.json                       arms full/traj/error
  results/raw_timeseries_v3_intersection/ROCKET_tsfix/results.json  per_fold probabilities
  results/fusion_v3_intersection_units/ROCKET_SVM_nested_threshold_tsfix/results.csv
      the published late fusion, used ONLY as a guard

GUARD: fusing the FULL 28-feature arm with MiniRocket must reproduce the published
late fusion: BA 0.7965, AUC 0.8456, confusion 29/4/6/15, the same predicted label
for every participant, and per-participant probabilities within PROB_TOL. If it
does not, these are not the probability streams the published fusion used, and
the script halts before reporting any new number.

The probabilities are not required to match to the last digit. When the inputs
are rebuilt from the raw Borealis deposit on another platform, the MiniRocket and
SVM probabilities differ from the published ones in about the fourth decimal
place (largest seen: 4.2e-4) while every reported metric and label is identical.
PROB_TOL = 1e-2 still rejects a different probability stream; the reported
difference is printed either way.

Scoring is identical to the feature-block run: equal-weight average of the two
calibrated probabilities, labels from the leave-one-out Youden threshold derived
from the other 53 participants. Those two functions are IMPORTED from the
feature-block module rather than reimplemented, so the rule cannot drift.
"""
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

# Repository root, found from this file (pipeline_v3/analysis/<script>.py).
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FB = os.path.join(ROOT, "results/feature_block_v3_tsfix/results.json")
RK = os.path.join(ROOT, "results/raw_timeseries_v3_intersection/ROCKET_tsfix/results.json")
PUB = os.path.join(
    ROOT, "results/fusion_v3_intersection_units/ROCKET_SVM_nested_threshold_tsfix/results.csv")
MOD = os.path.join(ROOT, "pipeline_v3/analysis/feature_block_classifiers_v3_tsfix.py")
OUT_DIR = os.path.join(ROOT, "results/fusion_kinematic_v3_tsfix")

PUB_BA = 0.7965
PUB_AUC = 0.8456
PUB_CM = (29, 4, 6, 15)
# Largest allowed per-participant probability difference from the published
# fusion. See the GUARD note above.
PROB_TOL = 1e-2


def halt(msg):
    sys.exit("HALT: {}".format(msg))


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT] + list(args)).decode().strip()


def load_scoring_module():
    with open(MOD) as fh:
        src = fh.read()
    if "__main__" not in src:
        halt("feature-block module has no main guard; importing it would re-run the arms")
    spec = importlib.util.spec_from_file_location("fb_scoring", MOD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for fn in ("youden_loo_labels", "score"):
        if not hasattr(mod, fn):
            halt("feature-block module does not expose {}".format(fn))
    return mod


def confusion(y, labels):
    tn = int(np.sum((y == 0) & (labels == 0)))
    fp = int(np.sum((y == 0) & (labels == 1)))
    fn = int(np.sum((y == 1) & (labels == 0)))
    tp = int(np.sum((y == 1) & (labels == 1)))
    return tn, fp, fn, tp


def rank_auc(y, proba):
    proba = np.asarray(proba, dtype=float)
    order = np.argsort(proba, kind="mergesort")
    sp = proba[order]
    ranks = np.empty(len(proba), dtype=float)
    seq = np.arange(1, len(proba) + 1, dtype=float)
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = seq[i:j + 1].mean()
        i = j + 1
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def metrics(y, labels, proba):
    tn, fp, fn, tp = confusion(y, labels)
    sens = tp / float(tp + fn)
    spec = tn / float(tn + fp)
    return {
        "balanced_accuracy": (sens + spec) / 2.0,
        "auc": rank_auc(y, proba),
        "sensitivity": sens,
        "specificity": spec,
        "confusion_tn_fp_fn_tp": [tn, fp, fn, tp],
        "younger_correct": "{}/{}".format(tn, tn + fp),
        "older_correct": "{}/{}".format(tp, tp + fn),
    }


def main():
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain"))
    if dirty:
        halt("working tree is dirty. Commit first so provenance records the code that ran.\n"
             + git("status", "--short"))

    mod = load_scoring_module()

    with open(FB) as fh:
        fb = json.load(fh)
    pids = [int(p) for p in fb["participant_ids"]]
    y = np.asarray([int(v) for v in fb["labels"]], dtype=int)
    for arm in ("full", "traj"):
        if arm not in fb["arms"]:
            halt("feature-block results have no '{}' arm".format(arm))
        if "probabilities" not in fb["arms"][arm]:
            halt("feature-block arm '{}' stored no probabilities".format(arm))
    p_full = np.asarray(fb["arms"]["full"]["probabilities"], dtype=float)
    p_traj = np.asarray(fb["arms"]["traj"]["probabilities"], dtype=float)

    with open(RK) as fh:
        rk = json.load(fh)
    rk_prob = {int(r["participant_id"]): float(r["probability"]) for r in rk["per_fold"]}
    rk_true = {int(r["participant_id"]): int(r["true"]) for r in rk["per_fold"]}
    if set(rk_prob) != set(pids):
        halt("participant sets differ between feature-block and MiniRocket")
    p_rock = np.asarray([rk_prob[p] for p in pids], dtype=float)
    y_rock = np.asarray([rk_true[p] for p in pids], dtype=int)
    if not np.array_equal(y, y_rock):
        halt("label vectors disagree between feature-block and MiniRocket")

    def fuse(p_a, p_b):
        fused = (p_a + p_b) / 2.0
        labels, thresholds = mod.youden_loo_labels(y, fused)
        labels = np.asarray(labels, dtype=int)
        return fused, labels, np.asarray(thresholds, dtype=float)

    # ---- GUARD: full 28-feature arm + MiniRocket must reproduce the published fusion
    f_full, lab_full, thr_full = fuse(p_full, p_rock)
    pub = pd.read_csv(PUB)
    pub_prob = dict(zip(pub["participant_id"].astype(int),
                        pub["prob_old_simple_avg_nested_youden"].astype(float)))
    if set(pub_prob) != set(pids):
        halt("published fusion covers a different participant set")
    worst = max(((abs(pub_prob[p] - f), p) for p, f in zip(pids, f_full)))
    m_full = metrics(y, lab_full, f_full)
    print("GUARD, full 28-feature SVM + MiniRocket")
    print("  max |reconstructed - published| probability = {:.3e} (participant {})".format(
        worst[0], worst[1]))
    print("  BA  {:.4f}   published {:.4f}".format(m_full["balanced_accuracy"], PUB_BA))
    print("  AUC {:.4f}   published {:.4f}".format(m_full["auc"], PUB_AUC))
    print("  confusion tn/fp/fn/tp {}   published {}".format(
        m_full["confusion_tn_fp_fn_tp"], list(PUB_CM)))
    pub_lab = dict(zip(pub["participant_id"].astype(int),
                       pub["predicted_simple_avg_nested_youden"].astype(int)))
    flipped = [p for p, lab in zip(pids, lab_full) if int(lab) != pub_lab[p]]
    print("  participants with a different predicted label: {}".format(len(flipped)))
    if worst[0] >= PROB_TOL:
        halt("reconstructed fusion probabilities differ from the published fusion by "
             "{:.3e}, more than {:g}".format(worst[0], PROB_TOL))
    if flipped:
        halt("reconstructed fusion labels differ from the published fusion for "
             "participant(s) {}".format(flipped))
    if abs(m_full["balanced_accuracy"] - PUB_BA) >= 1e-4:
        halt("reconstructed fusion BA does not reproduce the published value")
    if abs(m_full["auc"] - PUB_AUC) >= 1e-4:
        halt("reconstructed fusion AUC does not reproduce the published value")
    if tuple(m_full["confusion_tn_fp_fn_tp"]) != PUB_CM:
        halt("reconstructed fusion confusion matrix does not reproduce the published one")
    print("  GUARD PASSED\n")

    # ---- NEW: kinematic-only 20-feature arm + MiniRocket
    f_traj, lab_traj, thr_traj = fuse(p_traj, p_rock)
    m_traj = metrics(y, lab_traj, f_traj)

    # ---- single-arm references, scored under the identical rule
    lab_k, thr_k = mod.youden_loo_labels(y, p_traj)
    m_kin = metrics(y, np.asarray(lab_k, dtype=int), p_traj)
    lab_r, thr_r = mod.youden_loo_labels(y, p_rock)
    m_rock = metrics(y, np.asarray(lab_r, dtype=int), p_rock)

    lab_f, _ = mod.youden_loo_labels(y, p_full)
    m_svm_full = metrics(y, np.asarray(lab_f, dtype=int), p_full)

    rows = [
        ("SVM, full 28 features", m_svm_full),
        ("SVM, kinematic 20 features", m_kin),
        ("MiniRocket", m_rock),
        ("Late fusion, full 28 + MiniRocket (published)", m_full),
        ("Late fusion, kinematic 20 + MiniRocket (NEW)", m_traj),
    ]
    print("{:<48} {:>7} {:>7} {:>7} {:>7}  {:>9} {:>9}".format(
        "Model", "BA", "AUC", "Sens", "Spec", "Young", "Older"))
    for name, m in rows:
        print("{:<48} {:>6.1f}% {:>7.3f} {:>7.3f} {:>7.3f}  {:>9} {:>9}".format(
            name, 100 * m["balanced_accuracy"], m["auc"], m["sensitivity"],
            m["specificity"], m["younger_correct"], m["older_correct"]))

    print("\nNew fusion per-fold Youden threshold range: {:.4f} to {:.4f}".format(
        thr_traj.min(), thr_traj.max()))
    print("Published fusion threshold range:            {:.4f} to {:.4f}".format(
        thr_full.min(), thr_full.max()))

    # ---- disagreement structure, for the complementarity paragraph
    wrong_kin = set(p for p, t, l in zip(pids, y, lab_k) if t != l)
    wrong_rock = set(p for p, t, l in zip(pids, y, lab_r) if t != l)
    wrong_fuse = set(p for p, t, l in zip(pids, y, lab_traj) if t != l)
    older = set(p for p, t in zip(pids, y) if t == 1)
    def split(s):
        return "{} total ({} older, {} younger)".format(
            len(s), len(s & older), len(s - older))
    print("\nErrors, kinematic arm:      {}".format(split(wrong_kin)))
    print("Errors, MiniRocket arm:     {}".format(split(wrong_rock)))
    print("Errors, new fusion:         {}".format(split(wrong_fuse)))
    print("Both arms wrong:            {}".format(split(wrong_kin & wrong_rock)))
    print("Both wrong, fusion rescued: {}".format(
        split((wrong_kin & wrong_rock) - wrong_fuse)))
    print("Fusion lost (one arm right):{}".format(
        split(wrong_fuse - (wrong_kin & wrong_rock))))

    os.makedirs(OUT_DIR, exist_ok=True)
    payload = {
        "description": ("Late fusion of the kinematic-only 20-feature SVM with MiniRocket. "
                        "Rescore of persisted per-participant calibrated probabilities, no refit. "
                        "Guarded against the published full-28 fusion."),
        "participant_ids": pids,
        "labels": [int(v) for v in y],
        "arms": {
            "svm_kinematic_20": {"probabilities": p_traj.tolist(), "metrics": m_kin},
            "minirocket": {"probabilities": p_rock.tolist(), "metrics": m_rock},
        },
        "fusion_kinematic_minirocket": {
            "probabilities": f_traj.tolist(),
            "youden_labels": [int(v) for v in lab_traj],
            "thresholds": thr_traj.tolist(),
            "metrics": m_traj,
        },
        "guard_fusion_full28_minirocket": {
            "metrics": m_full,
            "max_abs_prob_diff_vs_published": worst[0],
            "published": {"balanced_accuracy": PUB_BA, "auc": PUB_AUC,
                          "confusion_tn_fp_fn_tp": list(PUB_CM)},
        },
        "provenance": {
            "script": "pipeline_v3/analysis/fuse_kinematic_rocket_v3_tsfix.py",
            "git_commit": commit,
            "git_dirty": dirty,
            "inputs": {"feature_block": FB, "minirocket": RK, "published_fusion_guard": PUB},
        },
    }
    out = os.path.join(OUT_DIR, "results.json")
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=2)

    table = pd.DataFrame({
        "participant_id": pids,
        "true": y,
        "prob_svm_kinematic20": p_traj,
        "prob_minirocket": p_rock,
        "prob_fusion": f_traj,
        "threshold": thr_traj,
        "pred_fusion": lab_traj,
    })
    table.to_csv(os.path.join(OUT_DIR, "per_participant.csv"), index=False)
    print("\nWrote {}".format(out))
    print("Wrote {}".format(os.path.join(OUT_DIR, "per_participant.csv")))
    print("git_commit {}  git_dirty {}".format(commit, dirty))


if __name__ == "__main__":
    main()
