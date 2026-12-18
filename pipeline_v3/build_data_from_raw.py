#!/usr/bin/env python3
"""
Build the three derived input files in data/ from the raw Borealis deposit.

Run from the repository root, normally through run_all.py:

    python3 run_all.py --only build_data --raw_dir /path/to/kim2026movement_vr_data_borealis

or directly:

    python3 pipeline_v3/build_data_from_raw.py /path/to/kim2026movement_vr_data_borealis

The deposit folder must contain VR_Participant_Data.xlsx and vr_task_data/
(the ContinuousData_*.bin and EventData_*.json session logs), as deposited.

Steps, in order:

  1. participants_intersection.csv
     Every participant on the Demographics sheet of VR_Participant_Data.xlsx,
     minus dataset.EXCLUSIONS. Columns subject_id, age, age_group, with older
     defined as age >= dataset.AGE_CUTOFF. Checked against the locked sample
     (N = 54, 33 younger / 21 older) by dataset.verify().

  2. stage1b_timestamps_participants_intersection.pkl
     pipeline_v3_stage1b_timestamps.py, run unmodified on the deposit's
     vr_task_data/ folder.

  3. trial_features_v3_participants_intersection_units.csv
     pipeline_v3_features_units.py, run unmodified on the step 2 pickle.

Existing files are never overwritten unless --rebuild is given. A file is only
built if every file after it in the chain is also missing, so the three files
cannot end up built from different inputs.

On hashes: steps 1 and 2 reproduce the published participant list and Stage 1b
pickle byte for byte. The features file does not match the published sha256:
the last digits of some floating-point values differ from the original build.
BOREALIS_BUILD_SHA256 is its hash when built from the deposit with the pinned
environment (Python 3.10.20, Linux x86-64); another platform may differ in the
same way. Every reported number reproduces from it, and the feature_block
stage halts if the full-28 arm does not reproduce BA 0.7338 / AUC 0.7720.
"""

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dataset  # noqa: E402

REPO_ROOT = dataset.REPO_ROOT
XLSX_NAME = "VR_Participant_Data.xlsx"
XLSX_SHEET = "Demographics"
RAW_SUBDIR = "vr_task_data"
ID_COLUMN = "Subject ID"
AGE_COLUMN = "Age (Years)"

# Published hashes, as listed in data/README.md.
PUBLISHED_SHA256 = {
    "participants": "ecf380d272112d9e34f69cdce9b1cacac51ae2709d630ba0fdccf88368c6feb4",
    "stage1b": "3c142d79fd7d24a58da2fe98d89761198b337f14e1962f523869e4b40c246fc3",
    "features": "dd89d143e130402a5ef31108082dfec0ca0b040eb2e363fab0c94cca04c63cc5",
}
# Features file built from the Borealis deposit by this script (Python 3.10.20,
# pinned packages, Linux x86-64). The other two files match PUBLISHED_SHA256.
BOREALIS_BUILD_SHA256 = {
    "features": "950f631a5e303172c9aea10ff0ec036b42c9807fe1cdf960d2d75af282bbc63b",
}

STAGE1B_SCRIPT = os.path.join(HERE, "pipeline_v3_stage1b_timestamps.py")
FEATURES_SCRIPT = os.path.join(HERE, "pipeline_v3_features_units.py")


def halt(msg):
    print("\nHALT: {}".format(msg))
    sys.exit(1)


def rel(path):
    return os.path.relpath(path, REPO_ROOT)


def check_deposit(raw_dir):
    xlsx = os.path.join(raw_dir, XLSX_NAME)
    task_dir = os.path.join(raw_dir, RAW_SUBDIR)
    if not os.path.isfile(xlsx):
        halt("{} not found in {}".format(XLSX_NAME, raw_dir))
    if not os.path.isdir(task_dir):
        halt("{}/ not found in {}".format(RAW_SUBDIR, raw_dir))
    return xlsx, task_dir


def build_participants(xlsx, task_dir, out_path):
    try:
        import openpyxl  # noqa: F401  pandas needs it to read .xlsx
    except ImportError:
        halt("openpyxl is required to read {}. pip install openpyxl==3.1.5".format(XLSX_NAME))
    import pandas as pd

    demo = pd.read_excel(xlsx, sheet_name=XLSX_SHEET)
    demo.columns = [str(c).strip() for c in demo.columns]
    for col in (ID_COLUMN, AGE_COLUMN):
        if col not in demo.columns:
            halt("column '{}' not found on the {} sheet".format(col, XLSX_SHEET))

    demo = demo.dropna(subset=[ID_COLUMN])
    demo[ID_COLUMN] = demo[ID_COLUMN].astype(int)
    if demo[ID_COLUMN].duplicated().any():
        dups = sorted(demo.loc[demo[ID_COLUMN].duplicated(), ID_COLUMN].unique())
        halt("duplicate subject IDs on the {} sheet: {}".format(XLSX_SHEET, dups))

    kept = demo[~demo[ID_COLUMN].isin(dataset.EXCLUSIONS)].sort_values(ID_COLUMN)
    print("  {} participants on the {} sheet, {} excluded, {} kept".format(
        len(demo), XLSX_SHEET, len(demo) - len(kept), len(kept)))

    age = pd.to_numeric(kept[AGE_COLUMN], errors="coerce")
    if age.isna().any():
        halt("non-numeric age for subject(s) {}".format(
            kept.loc[age.isna(), ID_COLUMN].tolist()))
    if (age != age.round()).any():
        halt("non-integer age for subject(s) {}".format(
            kept.loc[age != age.round(), ID_COLUMN].tolist()))

    # Every kept participant needs exactly one session of each log type.
    files = os.listdir(task_dir)
    problems = []
    for pid in kept[ID_COLUMN]:
        n_bin = sum(f.startswith("ContinuousData_{}_".format(pid)) and f.endswith(".bin") for f in files)
        n_json = sum(f.startswith("EventData_{}_".format(pid)) and f.endswith(".json") for f in files)
        if n_bin != 1 or n_json != 1:
            problems.append("{} ({} .bin, {} .json)".format(pid, n_bin, n_json))
    if problems:
        halt("expected one .bin and one .json per participant in {}/: {}".format(
            RAW_SUBDIR, ", ".join(problems)))

    out = pd.DataFrame({
        "subject_id": kept[ID_COLUMN].values,
        "age": age.astype(int).values,
    })
    out["age_group"] = ["Older" if a >= dataset.AGE_CUTOFF else "Young" for a in out["age"]]

    # Locked-sample check before anything is written.
    dataset.verify(participants_df=out, inputs=[], verbose=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # Explicit "\n": pandas otherwise uses os.linesep, which changes the file
    # (and its hash) on Windows.
    out.to_csv(out_path, index=False, lineterminator="\n")
    print("  wrote {}".format(rel(out_path)))


def run_script(args):
    print("  $ python3 " + " ".join(rel(a) if os.path.isabs(a) and a.startswith(REPO_ROOT) else a
                                     for a in args), flush=True)
    rc = subprocess.call([sys.executable, "-u"] + args, cwd=REPO_ROOT)
    if rc != 0:
        halt("{} exited {}".format(os.path.basename(args[0]), rc))


def report_hash(name, path):
    h = dataset.sha256(path)
    if h == PUBLISHED_SHA256.get(name):
        verdict = "matches published"
    elif h == BOREALIS_BUILD_SHA256.get(name):
        verdict = "matches the reference Borealis build (see data/README.md)"
    else:
        verdict = "matches neither reference hash; check with the feature_block stage"
    print("  {:<13} sha256 {}  {}".format(name, h[:16] + "...", verdict))


def main():
    ap = argparse.ArgumentParser(description="Build data/ inputs from the raw Borealis deposit.")
    ap.add_argument("raw_dir", help="the deposit folder (contains VR_Participant_Data.xlsx and vr_task_data/)")
    ap.add_argument("--rebuild", action="store_true", help="overwrite existing derived files")
    args = ap.parse_args()

    raw_dir = os.path.abspath(os.path.expanduser(args.raw_dir))
    xlsx, task_dir = check_deposit(raw_dir)
    print("Deposit: {}".format(raw_dir))

    chain = [
        ("participants", dataset.PARTICIPANTS_PATH),
        ("stage1b", dataset.STAGE1B_PATH),
        ("features", dataset.FEATURES_PATH),
    ]

    if args.rebuild:
        start = 0
    else:
        missing = [i for i, (_, p) in enumerate(chain) if not os.path.exists(p)]
        if not missing:
            print("\nAll three derived files already exist in data/. Nothing to build "
                  "(use --rebuild to overwrite).")
            return
        start = missing[0]
        stale = [rel(p) for _, p in chain[start + 1:] if os.path.exists(p)]
        if stale:
            halt("{} is missing but {} already exist(s) and would be left out of date. "
                 "Use --rebuild, or delete them.".format(rel(chain[start][1]), ", ".join(stale)))
        for name, p in chain[:start]:
            print("Using existing {}: {}".format(name, rel(p)))

    if start <= 0:
        print("\n[1/3] participant list")
        build_participants(xlsx, task_dir, dataset.PARTICIPANTS_PATH)
    if start <= 1:
        print("\n[2/3] per-frame traces (Stage 1b, several minutes)")
        run_script([STAGE1B_SCRIPT, dataset.PARTICIPANTS_PATH,
                    "--raw_data_dir", task_dir, "--output", dataset.STAGE1B_PATH])
    if start <= 2:
        print("\n[3/3] per-trial features")
        run_script([FEATURES_SCRIPT, dataset.STAGE1B_PATH, "--output", dataset.FEATURES_PATH])

    print("\nBuilt files")
    for name, p in chain:
        if not os.path.exists(p):
            halt("expected output missing: {}".format(rel(p)))
        report_hash(name, p)
    print("\nThe features file is not expected to match the published hash; see "
          "data/README.md.")


if __name__ == "__main__":
    main()
