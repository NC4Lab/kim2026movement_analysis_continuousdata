"""
Permutation test for the kinematic-only models, N = 54, cutoff 16.

SIBLING of permutation_test_fusion_v3_tsfix_strlabel.py. That script tests the
published late fusion of the FULL 28-feature SVM with MiniRocket, and its
p = .010 still stands for that model. After Manu's 2026-10-12 ruling the primary
analysis is the kinematic-only 20-feature SVM, which that null does not cover.

THREE NULLS FROM ONE PASS
-------------------------
The expensive part of a permutation is refitting the nested SVM arm under the
permuted labels. Once the permuted kinematic-SVM and MiniRocket probability
streams exist, scoring them separately and averaged costs nothing. So this run
produces the null distribution for all three candidate headline models at the
price of one, and the choice of which model leads the paper does not have to be
made before the run starts.

WHAT IS REUSED, AND WHY NOTHING DRIFTS
--------------------------------------
Imported from the parent rather than reimplemented: the ROCKET LOPO cache (which
is label-independent and already on disk, so no 19-minute rebuild), rocket_probs,
tuned_svm_probs with its nested hyperparameter re-selection, and the handcrafted
loader. Imported from the feature-block script: the ERROR_FEATURES list that
defines the 20/8 split, and youden_loo_labels, which is the exact scoring rule
behind the observed numbers this null is compared against.

The one substantive change from the parent is that ALL THREE models are scored
under the same leave-one-out Youden rule. The parent scored its arms at a fixed
0.5 while the fusion used Youden, which is why its per-arm nulls were unusable
(null_ba_svm hit 0.106 on permutation 0).

OBSERVED-SCORE GUARD
--------------------
Before a single permutation is spent, the unpermuted score is computed and
checked against the three values already on disk from the Oct-9 feature-block run
and the Oct-17 fusion rescore: kinematic-only 0.8074, MiniRocket 0.6515, fusion
0.8203. If any of them fails to reproduce, the pipeline assembled here is not the
one that produced the reported numbers, and the script halts rather than spending
four hours building a null around the wrong model.

CHECKPOINTING
-------------
Every permutation is appended to checkpoint.jsonl as it completes, and the run
resumes from it. Permutation i always uses seed PERM_SEED_BASE + i, the same base
as the parent, so the label shuffles are identical across the two tests and the
nulls are directly comparable. Safe to interrupt. Note that caffeinate does NOT
prevent clamshell sleep without an external display; closing the lid suspends the
process, and reopening resumes it.

Usage, foreground:
    conda run -n nc4_v2 --no-capture-output python3 -u \
        pipeline_v3/analysis/permutation_test_kinematic_fusion_v3_tsfix.py

Usage, background, survives closing the terminal:
    caffeinate -dis nohup python3 -u \
        pipeline_v3/analysis/permutation_test_kinematic_fusion_v3_tsfix.py \
        > results/permutation_tests_v3/kinematic_fusion_tsfix_cutoff16/run.log 2>&1 &
"""
import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ANALYSIS = os.path.join(REPO_ROOT, "pipeline_v3", "analysis")

PARENT_PATH = os.path.join(ANALYSIS, "permutation_test_fusion_v3_tsfix_strlabel.py")
BLOCKS_PATH = os.path.join(ANALYSIS, "feature_block_classifiers_v3_tsfix.py")

N_PERMUTATIONS = 200

# Observed statistics these nulls are built around.
#   kinematic-only : feature-block run, commit a760a09, 25/33 and 18/21
#   MiniRocket     : Table 5, 21/33 and 14/21
#   fusion         : fuse_kinematic_rocket_v3_tsfix.py, 29/33 and 16/21
OBSERVED = {
    "kinematic": 25.0 / 33.0 / 2 + 18.0 / 21.0 / 2,
    "rocket": 21.0 / 33.0 / 2 + 14.0 / 21.0 / 2,
    "fusion": 29.0 / 33.0 / 2 + 16.0 / 21.0 / 2,
}
OBSERVED_TOL = 1e-3
MODELS = ("kinematic", "rocket", "fusion")


def halt(msg):
    sys.exit("HALT: {}".format(msg))


def load_module(name, path):
    """Import a committed script by path, refusing one that would run on import."""
    if not os.path.isfile(path):
        halt("missing {}".format(path))
    with open(path) as fh:
        if "__main__" not in fh.read():
            halt("{} has no main guard; importing it would re-run it".format(path))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


parent = load_module("perm_parent", PARENT_PATH)
blocks = load_module("feature_blocks", BLOCKS_PATH)

for attr in ("load_or_build_cache", "rocket_probs", "tuned_svm_probs",
             "load_handcrafted", "TRIAL_CUTOFF", "PERM_SEED_BASE", "EXPECTED_N"):
    if not hasattr(parent, attr):
        halt("parent permutation script does not expose {}".format(attr))
for attr in ("ERROR_FEATURES", "youden_loo_labels"):
    if not hasattr(blocks, attr):
        halt("feature-block script does not expose {}".format(attr))

import dataset  # noqa: E402  parent put pipeline_v3 on sys.path

OUT_DIR = os.path.join(
    REPO_ROOT, "results", "permutation_tests_v3",
    dataset.model_name_for_cutoff("kinematic_fusion_tsfix", parent.TRIAL_CUTOFF))
CHECKPOINT_PATH = os.path.join(OUT_DIR, "checkpoint.jsonl")
REAL_SCORE_PATH = os.path.join(OUT_DIR, "real_score.json")
SUMMARY_PATH = os.path.join(OUT_DIR, "summary.json")

os.makedirs(OUT_DIR, exist_ok=True)


def git(*args):
    return subprocess.check_output(["git", "-C", REPO_ROOT] + list(args)).decode().strip()


def balanced_accuracy_youden(y, proba):
    """BA under the leave-one-out Youden rule, the same function Table 5 uses."""
    y = np.asarray(y, dtype=int)
    labels, _ = blocks.youden_loo_labels(y, np.asarray(proba, dtype=float))
    labels = np.asarray(labels, dtype=int)
    tp = float(np.sum((y == 1) & (labels == 1)))
    fn = float(np.sum((y == 1) & (labels == 0)))
    tn = float(np.sum((y == 0) & (labels == 0)))
    fp = float(np.sum((y == 0) & (labels == 1)))
    return (tp / (tp + fn) + tn / (tn + fp)) / 2.0


def score_once(cache, X_traj, pids_hc, pids, label_by_pid):
    """Both arms under the permuted labels, then all three models scored alike."""
    rocket_p = parent.rocket_probs(cache, label_by_pid)
    svm_p = parent.tuned_svm_probs(X_traj, pids_hc, label_by_pid)

    y = np.array([label_by_pid[p] for p in pids], dtype=int)
    p_kin = np.array([svm_p[p] for p in pids], dtype=float)
    p_rock = np.array([rocket_p[p] for p in pids], dtype=float)
    p_fus = (p_kin + p_rock) / 2.0

    return {
        "kinematic": balanced_accuracy_youden(y, p_kin),
        "rocket": balanced_accuracy_youden(y, p_rock),
        "fusion": balanced_accuracy_youden(y, p_fus),
    }


def read_checkpoint():
    done = {}
    if not os.path.exists(CHECKPOINT_PATH):
        return done
    with open(CHECKPOINT_PATH) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # partial final line from a hard kill
            done[rec["permutation"]] = rec
    return done


def append_checkpoint(rec):
    with open(CHECKPOINT_PATH, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def write_summary(observed, done, commit):
    if not done:
        return None
    out = {"n_permutations_completed": len(done),
           "n_permutations_target": N_PERMUTATIONS,
           "p_value_formula": "(E + 1) / (B + 1)",
           "git_commit": commit,
           "models": {}}
    for model in MODELS:
        nulls = np.array([r["null_ba"][model] for r in done.values()], dtype=float)
        n_done = len(nulls)
        exceed = int(np.sum(nulls >= observed[model]))
        out["models"][model] = {
            "observed_ba": observed[model],
            "n_exceedances": exceed,
            "p_value": (exceed + 1) / (n_done + 1),
            "null_mean": float(nulls.mean()),
            "null_std": float(nulls.std()),
            "null_max": float(nulls.max()),
            "min_achievable_p_at_this_B": 1.0 / (n_done + 1),
        }
    with open(SUMMARY_PATH, "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def main():
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=no"):
        halt("working tree is dirty. Commit first so provenance records the code that ran.\n"
             + git("status", "--short"))

    cache = parent.load_or_build_cache()
    pids = [int(p) for p in cache["unique_pids"]]

    X_all, y_hc, pids_hc, feature_cols, _ = parent.load_handcrafted()
    pids_hc = np.array([int(p) for p in pids_hc])

    if len(pids_hc) != parent.EXPECTED_N:
        halt("handcrafted side loaded {} participants, expected {}".format(
            len(pids_hc), parent.EXPECTED_N))
    if set(pids_hc) != set(pids):
        halt("participant sets differ between the ROCKET and handcrafted pipelines")

    # ---- the 20/8 split, taken from the feature-block script, not redefined here
    missing = [c for c in blocks.ERROR_FEATURES if c not in feature_cols]
    if missing:
        halt("spatial-error features absent from the matrix: {}".format(missing))
    traj_cols = [c for c in feature_cols if c not in blocks.ERROR_FEATURES]
    if len(feature_cols) != 28 or len(traj_cols) != 20:
        halt("expected 28 modelled features and 20 trajectory features, got {} and {}".format(
            len(feature_cols), len(traj_cols)))
    col_index = {c: k for k, c in enumerate(feature_cols)}
    X_traj = np.asarray(X_all)[:, [col_index[c] for c in traj_cols]]
    print("Feature split: {} modelled, {} trajectory, {} spatial error (dropped)".format(
        len(feature_cols), len(traj_cols), len(blocks.ERROR_FEATURES)), flush=True)

    true_label_by_pid = {int(p): int(l) for p, l in zip(pids_hc, y_hc)}

    # ---- observed score, computed once and cached
    if os.path.exists(REAL_SCORE_PATH):
        with open(REAL_SCORE_PATH) as fh:
            real = json.load(fh)
        observed = real["observed_ba"]
        print("Observed scores (cached): " + "  ".join(
            "{} {:.2f}%".format(m, 100 * observed[m]) for m in MODELS) + "\n", flush=True)
    else:
        print("Computing observed (unpermuted) scores ...", flush=True)
        t0 = time.time()
        observed = score_once(cache, X_traj, pids_hc, pids, true_label_by_pid)
        real = {"observed_ba": observed, "seconds": time.time() - t0, "git_commit": commit}
        with open(REAL_SCORE_PATH, "w") as fh:
            json.dump(real, fh, indent=2)
        print("  " + "  ".join("{} {:.2f}%".format(m, 100 * observed[m]) for m in MODELS))
        print("  took {:.0f}s\n".format(time.time() - t0), flush=True)

    for model in MODELS:
        delta = abs(observed[model] - OBSERVED[model])
        status = "ok" if delta < OBSERVED_TOL else "MISMATCH"
        print("  guard {:<10} computed {:.4f}  expected {:.4f}  delta {:.5f}  {}".format(
            model, observed[model], OBSERVED[model], delta, status), flush=True)
    bad = [m for m in MODELS if abs(observed[m] - OBSERVED[m]) >= OBSERVED_TOL]
    if bad:
        halt("observed scores do not reproduce the reported numbers for: {}. "
             "The null built here would not apply to the reported models. "
             "Nothing has been spent.".format(", ".join(bad)))
    print("  GUARD PASSED, all three observed scores reproduce\n", flush=True)

    # ---- permutations
    done = read_checkpoint()
    todo = [i for i in range(N_PERMUTATIONS) if i not in done]
    print("Checkpoint: {} done, {} remaining (target {})".format(
        len(done), len(todo), N_PERMUTATIONS), flush=True)
    if done:
        s = write_summary(observed, done, commit)
        print("  current p: " + "  ".join(
            "{} {:.4f}".format(m, s["models"][m]["p_value"]) for m in MODELS) + "\n",
            flush=True)

    t_start = time.time()
    for count, i in enumerate(todo, start=1):
        rng = np.random.default_rng(parent.PERM_SEED_BASE + i)
        shuffled = rng.permutation(np.array([true_label_by_pid[p] for p in pids]))
        perm_label_by_pid = {p: int(l) for p, l in zip(pids, shuffled)}

        t0 = time.time()
        null_ba = score_once(cache, X_traj, pids_hc, pids, perm_label_by_pid)
        elapsed = time.time() - t0

        rec = {"permutation": i, "seed": parent.PERM_SEED_BASE + i,
               "null_ba": null_ba, "seconds": elapsed}
        append_checkpoint(rec)
        done[i] = rec
        summary = write_summary(observed, done, commit)

        per = (time.time() - t_start) / count
        eta = per * (len(todo) - count) / 3600.0
        print("[perm {:>3}] null BA  kin {:5.2f}%  rock {:5.2f}%  fus {:5.2f}%  | "
              "{:4.0f}s | {}/{} | p  kin {:.4f}  rock {:.4f}  fus {:.4f} | ETA {:.1f}h".format(
                  i, 100 * null_ba["kinematic"], 100 * null_ba["rocket"],
                  100 * null_ba["fusion"], elapsed, len(done), N_PERMUTATIONS,
                  summary["models"]["kinematic"]["p_value"],
                  summary["models"]["rocket"]["p_value"],
                  summary["models"]["fusion"]["p_value"], eta), flush=True)

    summary = write_summary(observed, done, commit)
    print("\n" + "=" * 74)
    print("  PERMUTATION TEST, kinematic-only models, N = 54, cutoff 16")
    print("=" * 74)
    print("  Permutations completed: {}".format(summary["n_permutations_completed"]))
    print("  {:<12} {:>9} {:>10} {:>10} {:>9} {:>9}".format(
        "Model", "Observed", "Null mean", "Null max", "Exceed", "p"))
    for model in MODELS:
        m = summary["models"][model]
        print("  {:<12} {:>8.2f}% {:>9.2f}% {:>9.2f}% {:>9} {:>9.4f}".format(
            model, 100 * m["observed_ba"], 100 * m["null_mean"],
            100 * m["null_max"], m["n_exceedances"], m["p_value"]))
    print("  Smallest attainable p at this B: {:.4f}".format(
        summary["models"]["fusion"]["min_achievable_p_at_this_B"]))
    print("=" * 74)
    print("\nSaved: {}".format(SUMMARY_PATH))
    print("Saved: {}".format(CHECKPOINT_PATH))


if __name__ == "__main__":
    main()
