#!/usr/bin/env python3
"""
Single entry point for every analysis reported in the paper.

Run from the repository root:

    python3 run_all.py --check          environment and input check only
    python3 run_all.py --list           show the stages and what each writes
    python3 run_all.py                  run every stage in order
    python3 run_all.py --only figures captions
    python3 run_all.py --skip permutation
    python3 run_all.py --raw_dir /path/to/kim2026movement_vr_data_borealis

The first stage, build_data, builds the three derived input files in data/
from the raw Borealis deposit. It needs --raw_dir. Without --raw_dir it is
skipped when the three files are already in data/, and halts otherwise.

Every stage is an existing script, run unmodified as a subprocess from the
repository root. This file adds no analysis of its own: it checks the
environment, checks the inputs each selected stage needs, runs the stages in
dependency order, and stops at the first failure.

The committed results/ tree already contains the published output of every
stage, so the figure stages can be run on their own without recomputing the
models. Re-running a model stage overwrites its directory in place.

Cost warning: the permutation stage draws 200 null permutations and takes
hours. Use --skip permutation when rebuilding figures from committed results.
"""

import argparse
import importlib.metadata as md
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "pipeline_v3"))

PYTHON_EXPECTED = "3.10.20"

# (pip name, import name, pinned version). Pins match requirements.txt and the
# environment every published number was produced in.
PACKAGES = [
    ("matplotlib", "matplotlib", "3.10.9"),
    ("msgpack", "msgpack", "1.1.2"),
    ("numba", "numba", "0.65.1"),
    ("numpy", "numpy", "2.2.6"),
    ("pandas", "pandas", "2.3.3"),
    ("pillow", "PIL", "12.2.0"),
    ("scikit-learn", "sklearn", "1.7.2"),
    ("scipy", "scipy", "1.15.3"),
    ("sktime", "sktime", "1.0.0"),
]

STAGES = [
    {
        "key": "build_data",
        "script": "pipeline_v3/build_data_from_raw.py",
        "needs": (),
        "cost": "a few minutes",
        "writes": "data/participants_intersection.csv, data/stage1b_timestamps_participants_intersection.pkl, "
                  "data/trial_features_v3_participants_intersection_units.csv",
        "what": "Builds the three derived inputs from the raw Borealis deposit (--raw_dir). "
                "Never overwrites existing files unless --rebuild.",
    },
    {
        "key": "tune_svm",
        "script": "pipeline_v3/models/tune_svm_v3_nested_regularized_intersection_units.py",
        "needs": ("participants", "features"),
        "cost": "tens of minutes",
        "writes": "results/handcrafted_features_v3_intersection/SVM_tuned_nested_regularized/",
        "what": "Tuned nested LOPO SVM on the 28 modelled features.",
    },
    {
        "key": "feature_block",
        "script": "pipeline_v3/analysis/feature_block_classifiers_v3_tsfix.py",
        "needs": ("participants", "features"),
        "cost": "tens of minutes",
        "writes": "results/feature_block_v3_tsfix/",
        "what": "Kinematic-20, full-28 and error-8 arms. Halts unless the full arm reproduces BA 0.7338 / AUC 0.7720.",
    },
    {
        "key": "rocket",
        "script": "pipeline_v3/models/rocket_v3_intersection_tsfix.py",
        "needs": ("participants", "stage1b"),
        "cost": "tens of minutes",
        "writes": "results/raw_timeseries_v3_intersection/ROCKET_tsfix/",
        "what": "MiniRocket on the 14 raw trajectory channels, LOPO.",
    },
    {
        "key": "matched_arms",
        "script": "pipeline_v3/analysis/matched_threshold_arms_v3_tsfix.py",
        "needs": (),
        "cost": "seconds",
        "writes": "results/threshold_matched_arms_v3_tsfix/",
        "what": "Rescores the saved tuned-SVM and MiniRocket probabilities at a matched per-fold Youden threshold. No refit.",
    },
    {
        "key": "fusion",
        "script": "pipeline_v3/analysis/fuse_kinematic_rocket_v3_tsfix.py",
        "needs": (),
        "cost": "seconds",
        "writes": "results/fusion_kinematic_v3_tsfix/",
        "what": "Late fusion of the kinematic SVM with MiniRocket. Halts unless the full-28 fusion reproduces the committed guard's metrics and labels.",
    },
    {
        "key": "permutation",
        "script": "pipeline_v3/analysis/permutation_test_kinematic_fusion_v3_tsfix.py",
        "needs": ("participants", "features", "stage1b"),
        "cost": "HOURS, 200 permutations",
        "writes": "results/permutation_tests_v3/kinematic_fusion_tsfix/",
        "what": "Null distributions for the kinematic, MiniRocket and fusion models. Checkpointed, so an interrupted run resumes.",
    },
    {
        "key": "figures",
        "script": "pipeline_v3/analysis/make_figures_v3_kinematic.py",
        "needs": (),
        "cost": "seconds",
        "writes": "results/figures_v3_kinematic/",
        "what": "Figure 4 (ROC), Figure 5 (confusion matrices), Supplementary Figure 2 (permutation null). Every number read from disk.",
    },
    {
        "key": "captions",
        "script": "pipeline_v3/analysis/caption_figures_v3_kinematic.py",
        "needs": (),
        "cost": "seconds",
        "writes": "results/figures_v3_kinematic/*_captioned.png",
        "what": "Burns the manuscript captions into the figure PNGs. Originals are left untouched.",
    },
]

KEYS = [s["key"] for s in STAGES]


def fail(msg):
    print("\nHALT: {}".format(msg))
    sys.exit(1)


def check_python():
    actual = "{}.{}.{}".format(*sys.version_info[:3])
    ok = actual == PYTHON_EXPECTED
    print("  python {:<12} {}".format(actual, "ok" if ok else "expected " + PYTHON_EXPECTED))
    return ok


def check_packages():
    all_ok = True
    for pip_name, import_name, pinned in PACKAGES:
        try:
            __import__(import_name)
        except ImportError:
            print("  {:<14} MISSING".format(pip_name))
            all_ok = False
            continue
        try:
            found = md.version(pip_name)
        except md.PackageNotFoundError:
            found = "unknown"
        if found == pinned:
            print("  {:<14} {:<10} ok".format(pip_name, found))
        else:
            print("  {:<14} {:<10} expected {}".format(pip_name, found, pinned))
    return all_ok


def check_deposit(raw_dir):
    """Check the raw deposit folder the build_data stage will read."""
    all_ok = True
    for name, kind in (("VR_Participant_Data.xlsx", "file"), ("vr_task_data", "dir")):
        path = os.path.join(raw_dir, name)
        ok = os.path.isfile(path) if kind == "file" else os.path.isdir(path)
        print("  {:<14} {}{}".format("deposit", "" if ok else "MISSING  ", path))
        all_ok = all_ok and ok
    try:
        __import__("openpyxl")
        print("  {:<14} {:<10} ok (needed to read the .xlsx)".format("openpyxl", md.version("openpyxl")))
    except ImportError:
        print("  {:<14} MISSING (needed to read the .xlsx)".format("openpyxl"))
        all_ok = False
    return all_ok


def check_inputs(selected, building=False):
    """Check the derived inputs the selected stages need.

    When build_data is going to run, the files it writes need not exist yet.
    """
    import dataset

    paths = {
        "participants": dataset.PARTICIPANTS_PATH,
        "features": dataset.FEATURES_PATH,
        "stage1b": dataset.STAGE1B_PATH,
    }
    needed = sorted({n for s in selected for n in s["needs"]})
    if building:
        for name in needed:
            print("  {:<14} built by build_data  {}".format(name, os.path.relpath(paths[name], ROOT)))
        return True
    if not needed:
        print("  no input files needed by the selected stages")
        return True

    all_ok = True
    for name in needed:
        path = paths[name]
        rel = os.path.relpath(path, ROOT)
        if os.path.exists(path):
            print("  {:<14} {}".format(name, rel))
        else:
            print("  {:<14} MISSING  {}".format(name, rel))
            all_ok = False
    return all_ok


def run_stage(stage, extra_args=()):
    script = os.path.join(ROOT, stage["script"])
    if not os.path.exists(script):
        fail("stage script not found: {}".format(stage["script"]))

    print("\n" + "=" * 78)
    print("STAGE {}  ({})".format(stage["key"], stage["cost"]))
    print(stage["script"])
    print("=" * 78, flush=True)

    rc = subprocess.call([sys.executable, "-u", script] + list(extra_args), cwd=ROOT)
    if rc != 0:
        fail("stage {} exited {}".format(stage["key"], rc))
    print("\nstage {} complete".format(stage["key"]), flush=True)


def main():
    ap = argparse.ArgumentParser(description="Run the analyses reported in the paper.")
    ap.add_argument("--check", action="store_true", help="run the environment and input check, then stop")
    ap.add_argument("--list", action="store_true", help="list the stages and exit")
    ap.add_argument("--only", nargs="+", metavar="STAGE", help="run only these stages")
    ap.add_argument("--skip", nargs="+", metavar="STAGE", help="run every stage except these")
    ap.add_argument("--raw_dir", metavar="DIR",
                    help="raw Borealis deposit folder (VR_Participant_Data.xlsx, vr_task_data/), read by build_data")
    ap.add_argument("--rebuild", action="store_true",
                    help="let build_data overwrite derived files already in data/")
    args = ap.parse_args()

    if args.list:
        for s in STAGES:
            print("\n{}  ({})".format(s["key"], s["cost"]))
            print("  script: {}".format(s["script"]))
            print("  writes: {}".format(s["writes"]))
            print("  {}".format(s["what"]))
        return

    for given in (args.only or []) + (args.skip or []):
        if given not in KEYS:
            fail("unknown stage '{}'. Known stages: {}".format(given, ", ".join(KEYS)))

    selected = STAGES
    if args.only:
        selected = [s for s in STAGES if s["key"] in args.only]
    if args.skip:
        selected = [s for s in selected if s["key"] not in args.skip]
    if not selected:
        fail("no stages selected")

    # build_data runs only with --raw_dir. Without it the stage is dropped when
    # the derived files are already in data/, and the input check below halts
    # when they are not.
    import dataset
    derived = (dataset.PARTICIPANTS_PATH, dataset.STAGE1B_PATH, dataset.FEATURES_PATH)
    building = False
    if any(s["key"] == "build_data" for s in selected):
        if args.raw_dir:
            building = True
            args.raw_dir = os.path.abspath(os.path.expanduser(args.raw_dir))
        else:
            explicit = bool(args.only) and "build_data" in args.only
            if explicit or not all(os.path.exists(p) for p in derived):
                fail("build_data needs --raw_dir, the folder holding the raw Borealis deposit "
                     "(VR_Participant_Data.xlsx and vr_task_data/). See data/README.md.")
            print("build_data skipped: the derived files are already in data/ and no --raw_dir was given.\n")
            selected = [s for s in selected if s["key"] != "build_data"]
            if not selected:
                fail("no stages selected")
    elif args.raw_dir or args.rebuild:
        fail("--raw_dir and --rebuild only apply to the build_data stage")

    print("Environment")
    py_ok = check_python()
    pkg_ok = check_packages()
    print("\nInputs")
    in_ok = check_inputs(selected, building=building)
    if building:
        print("\nRaw deposit (build_data)")
        in_ok = check_deposit(args.raw_dir) and in_ok

    if not pkg_ok:
        fail("a required package is missing. See requirements.txt.")
    if not in_ok and building:
        fail("the --raw_dir folder is missing part of the deposit, or openpyxl is not installed.")
    if not in_ok:
        fail("a required input file is missing. See data/README.md, or pass --raw_dir "
             "to build the derived files from the Borealis deposit.")
    if not py_ok:
        print("\nWARNING: Python version differs from the one every published "
              "number was produced on. Results may not reproduce exactly.")

    print("\nALL PRESENT")

    if args.check:
        print("\nCheck only. No stages were run.")
        return

    print("\nPlan, in order:")
    for s in selected:
        print("  {:<14} {}".format(s["key"], s["cost"]))

    for s in selected:
        extra = ()
        if s["key"] == "build_data":
            extra = [args.raw_dir] + (["--rebuild"] if args.rebuild else [])
        run_stage(s, extra)

    print("\n" + "=" * 78)
    print("Done. {} stage(s) completed.".format(len(selected)))
    print("=" * 78)


if __name__ == "__main__":
    main()
