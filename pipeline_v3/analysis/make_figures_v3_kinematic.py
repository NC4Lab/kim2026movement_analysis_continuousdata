#!/usr/bin/env python3
"""
Manuscript figures, kinematic-primary set.

Sibling of make_figures_v3_cutoff16_tsfix_youden3.py, which is NOT edited. That
script is superseded for manuscript use because it plots the all-features SVM and
the full-28 late fusion, both displaced when the kinematic-only model became
primary (Manu, 2026-10-12). Its figures remain correct for the models they show.

Three models are plotted, matching the primary analysis:
  SVM (kinematic)  the 20 trajectory-derived features
  MiniRocket       the 14 raw trajectory channels
  Late fusion      kinematic SVM + MiniRocket, equal-weight average

The all-features SVM appears in Table 5 as the comparison that justifies dropping
the 8 task-performance features, but it is not plotted: a fourth curve and a
fourth confusion panel would crowd the figures without adding to the primary
story.

Every number is read from disk. Nothing is refit. Sources:

  kinematic  results/feature_block_v3_tsfix/results.json
             arms.traj probabilities and youden_labels
  MiniRocket results/threshold_matched_arms_v3_tsfix/results.csv
             arm ROCKET, columns probability and pred_loo_youden
  fusion     results/fusion_kinematic_v3_tsfix/per_participant.csv
             columns prob_fusion and pred_fusion
  null       results/permutation_tests_v3/kinematic_fusion_tsfix/
             checkpoint.jsonl plus summary.json

Expected balanced accuracies and AUCs are READ from each model's own results file
rather than hardcoded, and the figure halts if a value recomputed from the
per-participant columns disagrees with the stored metric.

Supplementary Figure 2 plots the null for the PRIMARY model, the kinematic SVM,
not the fusion. Its observed value sits inside the sampled null range (2 of 200
permutations exceeded it), so the figure shows a real right tail rather than the
fusion's empty one, which would only show the resolution floor of the test.

Outputs to results/figures_v3_kinematic/:
  fig4_roc.{pdf,png}              Figure 4
  fig5_confusion.{pdf,png}        Figure 5
  supp_fig2_null.{pdf,png}        Supplementary Figure 2
  figures.provenance.json

File names carry the manuscript figure numbers, unlike the previous set whose
fig1/fig2 names no longer matched the Figure 4 and Figure 5 they fed.

Halts on a dirty tree, on a missing input, or on any metric that fails to
reproduce its stored value.
"""

import csv
import datetime
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             roc_auc_score, roc_curve)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "figures_v3_kinematic")

BLOCKS_JSON = "results/feature_block_v3_tsfix/results.json"
ARMS_CSV = "results/threshold_matched_arms_v3_tsfix/results.csv"
FUSION_JSON = "results/fusion_kinematic_v3_tsfix/results.json"
FUSION_CSV = "results/fusion_kinematic_v3_tsfix/per_participant.csv"
PERM_DIR = "results/permutation_tests_v3/kinematic_fusion_tsfix"
PERM_CHECKPOINT = f"{PERM_DIR}/checkpoint.jsonl"
PERM_SUMMARY = f"{PERM_DIR}/summary.json"

KIN = "SVM (kinematic)"
ROCK = "MiniRocket"
FUS = "Late fusion"
ORDER = [KIN, ROCK, FUS]

COLORS = {KIN: "#4C72B0", ROCK: "#DD8452", FUS: "#55A868"}
LINESTYLES = {KIN: "--", ROCK: "-.", FUS: "-"}

# MiniRocket is the one model whose published values predate this round, so its
# expected numbers are stated here. The other two are read from their own files.
ROCKET_EXPECTED = {"ba": 0.6515, "ba_tol": 1e-3,
                   "auc": 0.8268398268398268, "auc_tol": 1e-9}

TOL = 1e-9
N_TOTAL, N_YOUNGER, N_OLDER = 54, 33, 21
TRIAL_CUTOFF = 16

# The permutation model key whose null is plotted in Supplementary Figure 2.
NULL_MODEL_KEY = "kinematic"
NULL_MODEL_LABEL = KIN


def abspath(rel):
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        sys.exit(f"HALT: missing input {rel}")
    return p


def sha256(rel):
    h = hashlib.sha256()
    with open(abspath(rel), "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args]).decode().strip()


# ---------------------------------------------------------------- provenance

GIT_COMMIT = git("rev-parse", "HEAD")
GIT_DIRTY = bool(git("status", "--porcelain", "--untracked-files=no"))
if GIT_DIRTY and "--allow-dirty" not in sys.argv:
    sys.exit("HALT: working tree is dirty. Commit before running, so provenance "
             "records the code that actually ran. Override with --allow-dirty "
             "only for a throwaway preview that will not be cited.")

# ---------------------------------------------------------------------- load

models = {}

blocks = json.load(open(abspath(BLOCKS_JSON)))
if "traj" not in blocks["arms"]:
    sys.exit(f"HALT: no 'traj' arm in {BLOCKS_JSON}")
traj = blocks["arms"]["traj"]
models[KIN] = dict(
    y=np.array([int(v) for v in blocks["labels"]]),
    p=np.array([float(v) for v in traj["probabilities"]]),
    yh=np.array([int(v) for v in traj["youden_labels"]]),
    expected={"ba": float(traj["metrics"]["balanced_accuracy"]), "ba_tol": TOL,
              "auc": float(traj["metrics"]["auc"]), "auc_tol": TOL},
    src=BLOCKS_JSON)

rows = list(csv.DictReader(open(abspath(ARMS_CSV))))
arms_present = sorted({r["arm"] for r in rows})
if "ROCKET" not in arms_present:
    sys.exit(f"HALT: arm 'ROCKET' not in {ARMS_CSV}. Present: {arms_present}")
sub = [r for r in rows if r["arm"] == "ROCKET"]
models[ROCK] = dict(
    y=np.array([int(r["true"]) for r in sub]),
    p=np.array([float(r["probability"]) for r in sub]),
    yh=np.array([int(r["pred_loo_youden"]) for r in sub]),
    expected=ROCKET_EXPECTED,
    src=ARMS_CSV)

fus_json = json.load(open(abspath(FUSION_JSON)))
fus_metrics = fus_json["fusion_kinematic_minirocket"]["metrics"]
frows = list(csv.DictReader(open(abspath(FUSION_CSV))))
models[FUS] = dict(
    y=np.array([int(r["true"]) for r in frows]),
    p=np.array([float(r["prob_fusion"]) for r in frows]),
    yh=np.array([int(r["pred_fusion"]) for r in frows]),
    expected={"ba": float(fus_metrics["balanced_accuracy"]), "ba_tol": TOL,
              "auc": float(fus_metrics["auc"]), "auc_tol": TOL},
    src=FUSION_CSV)

# ------------------------------------------------------------------- verify

print(f"{'model':<18}{'n':>4}{'BA':>10}{'expected':>10}"
      f"{'AUC':>10}{'expected':>10}  check")
failures = []
for label in ORDER:
    m = models[label]
    n = len(m["y"])
    if n != N_TOTAL:
        failures.append(f"{label}: n={n}, expected {N_TOTAL}")
    counts = (int((m["y"] == 0).sum()), int((m["y"] == 1).sum()))
    if counts != (N_YOUNGER, N_OLDER):
        failures.append(f"{label}: group sizes {counts}, expected "
                        f"({N_YOUNGER}, {N_OLDER})")
    m["ba"] = balanced_accuracy_score(m["y"], m["yh"])
    m["auc"] = roc_auc_score(m["y"], m["p"])
    exp = m["expected"]
    ok_ba = abs(m["ba"] - exp["ba"]) < exp["ba_tol"]
    ok_auc = abs(m["auc"] - exp["auc"]) < exp["auc_tol"]
    if not ok_ba:
        failures.append(f"{label}: BA {m['ba']:.9f} != {exp['ba']}")
    if not ok_auc:
        failures.append(f"{label}: AUC {m['auc']:.9f} != {exp['auc']}")
    print(f"{label:<18}{n:>4}{m['ba']:>10.4f}{exp['ba']:>10.4f}"
          f"{m['auc']:>10.4f}{exp['auc']:>10.4f}  "
          f"{'ok' if ok_ba and ok_auc else 'FAIL'}")

# The three models must agree on who was younger and who was older, otherwise
# the panels are not describing the same 54 people.
for label in ORDER[1:]:
    if not np.array_equal(models[ORDER[0]]["y"], models[label]["y"]):
        failures.append(f"{label}: label vector differs from {ORDER[0]}")

perm = [json.loads(line) for line in open(abspath(PERM_CHECKPOINT)) if line.strip()]
null = np.array([float(r["null_ba"][NULL_MODEL_KEY]) for r in perm])
summary = json.load(open(abspath(PERM_SUMMARY)))
if NULL_MODEL_KEY not in summary["models"]:
    sys.exit(f"HALT: permutation summary has no model {NULL_MODEL_KEY!r}")
msum = summary["models"][NULL_MODEL_KEY]
real = float(msum["observed_ba"])

B = len(null)
E = int((null >= real).sum())
p_recomputed = (E + 1) / (B + 1)
p_floor = 1.0 / (B + 1)
if B != int(summary["n_permutations_target"]):
    failures.append(f"permutation: {B} records, target "
                    f"{summary['n_permutations_target']}")
if E != int(msum["n_exceedances"]):
    failures.append(f"permutation: E={E}, summary says {msum['n_exceedances']}")
if abs(p_recomputed - float(msum["p_value"])) > 1e-12:
    failures.append(f"permutation: p={p_recomputed}, summary says {msum['p_value']}")
if abs(real - models[NULL_MODEL_LABEL]["ba"]) > 1e-12:
    failures.append("permutation: observed_ba does not match the BA computed "
                    "from the per-participant columns")
print(f"{'null':<18}{B:>4}{null.mean():>10.4f}{'':>10}{'':>10}{'':>10}  "
      f"p = {p_recomputed:.4f} (E = {E})")

if failures:
    print("\nHALT: stored values did not reproduce.")
    for f in failures:
        print("  " + f)
    sys.exit(1)

os.makedirs(OUT, exist_ok=True)

# ----------------------------------------------------------------- figure 4

fig, ax = plt.subplots(figsize=(4.6, 4.4))
for label in ORDER:
    m = models[label]
    fpr, tpr, _ = roc_curve(m["y"], m["p"])
    ax.plot(fpr, tpr, color=COLORS[label], ls=LINESTYLES[label], lw=1.7,
            label=f"{label} (AUC = {m['auc']:.3f})")
ax.plot([0, 1], [0, 1], color="0.6", lw=0.9, ls=":")
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_aspect("equal")
ax.legend(loc="lower right", frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig4_roc.{ext}"), dpi=300)
plt.close(fig)

# ----------------------------------------------------------------- figure 5

fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.5))
for ax, label in zip(axes, ORDER):
    m = models[label]
    cm = confusion_matrix(m["y"], m["yh"], labels=[0, 1])
    ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            frac = cm[i, j] / cm[i].sum()
            ax.text(j, i, f"{cm[i, j]}\n{frac:.0%}", ha="center", va="center",
                    fontsize=11, color="white" if frac > 0.5 else "black")
    ax.set_xticks([0, 1], ["Younger", "Older"])
    ax.set_yticks([0, 1], ["Younger", "Older"])
    ax.set_xlabel("Predicted")
    if label == ORDER[0]:
        ax.set_ylabel("Observed")
    ax.set_title(f"{label}\nBA = {m['ba']:.3f}", fontsize=10)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig5_confusion.{ext}"), dpi=300)
plt.close(fig)

# -------------------------------------------------------- supplementary fig 2

fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.hist(null, bins=24, color="0.75", edgecolor="white", linewidth=0.6)
ax.axvline(real, color="#C44E52", lw=1.8)
ax.annotate(f"observed = {real:.3f}\np = {p_recomputed:.3f}",
            xy=(real, ax.get_ylim()[1] * 0.92), xytext=(-8, 0),
            textcoords="offset points", ha="right", va="top", fontsize=9,
            color="#C44E52")
ax.axvline(0.5, color="0.4", lw=0.9, ls=":")
ax.set_xlabel("Balanced accuracy under permuted labels")
ax.set_ylabel("Permutations")
ax.set_title(f"{NULL_MODEL_LABEL}, {B} label permutations", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"supp_fig2_null.{ext}"), dpi=300)
plt.close(fig)

# --------------------------------------------------------------- provenance

json.dump({
    "script": "pipeline_v3/analysis/make_figures_v3_kinematic.py",
    "supersedes": "pipeline_v3/analysis/make_figures_v3_cutoff16_tsfix_youden3.py",
    "supersedes_reason": ("that set plots the all-features SVM and the full-28 "
                          "late fusion, both displaced when the kinematic-only "
                          "model became primary"),
    "git_commit": GIT_COMMIT,
    "git_dirty": GIT_DIRTY,
    "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "sample": {"n": N_TOTAL, "n_younger": N_YOUNGER, "n_older": N_OLDER,
               "trial_cutoff": TRIAL_CUTOFF},
    "inputs": {rel: sha256(rel) for rel in
               (BLOCKS_JSON, ARMS_CSV, FUSION_JSON, FUSION_CSV,
                PERM_CHECKPOINT, PERM_SUMMARY)},
    "figure_values": {label: {"ba": models[label]["ba"], "auc": models[label]["auc"],
                              "source": models[label]["src"]}
                      for label in ORDER},
    "permutation": {"model_plotted": NULL_MODEL_KEY, "B": B, "E": E,
                    "p_value": p_recomputed,
                    "p_value_floor_at_this_B": p_floor,
                    "null_mean": float(null.mean()),
                    "null_std": float(null.std(ddof=0)),
                    "null_max": float(null.max())},
    "all_models_p": {k: summary["models"][k]["p_value"] for k in summary["models"]},
}, open(os.path.join(OUT, "figures.provenance.json"), "w"), indent=2)

print(f"\nwrote {OUT}")
