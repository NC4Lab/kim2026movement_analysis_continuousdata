"""
generate_participant_lists_v3.py

Builds two participant list files for V3, both derived from
participants.csv (the confirmed reliable source, see V3_LOG.md) and
the raw file list on disk. Standalone from V1/V2 code, though it reads
participants.csv as a data source, not as reused logic.

- participants_clean.csv: excludes all 13 Exclusion=Y flagged
  participants plus 118 (14 total excluded from the 65 raw pool).
- participants_inclusive.csv: matches V2's true final exclusion list,
  7 excluded (108, 109, 118, 129, 134, 152, 191).

Both files have columns: subject_id, age, age_group.

Run directly: python3 pipeline_v3/generate_participant_lists_v3.py
"""

import os
import re
import pandas as pd

RAW_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARTICIPANTS_CSV = os.path.join(REPO_ROOT, "participants.csv")
OUT_DIR = os.path.join(REPO_ROOT, "pipeline_v3")

AGE_CUTOFF = 55  # Young <= 55, Older > 55, per study design, no gap

# The 13 participants marked Exclusion == Y in the demographics sheet
Y_FLAGGED = ["106", "108", "191", "113", "134", "192", "109", "129", "174", "159", "199", "152", "146"]

# 104 has zero raw files on disk and was never part of the 65-participant
# raw pool at all. It is excluded automatically by having no data, a
# separate category from participants who have raw files but were
# excluded by V2. Kept here only for documentation clarity, this is a
# no-op in the exclusion set math since 104 is never in raw_ids.
NO_FILES = ["104"]

# 118 has no demographics row (never flagged Y, since there was no row
# to flag) but has only 2 real trials and is confirmed absent from
# normalized.npy, genuinely excluded by V2 despite no documented reason
# found so far.
NO_DEMOGRAPHICS_LOW_TRIALS = ["118"]

# V2's true final exclusion list, confirmed via full_participant_reconciliation_v3.py:
# every raw participant ID checked directly against normalized.npy's keys.
V2_TRUE_EXCLUSIONS = ["108", "109", "118", "129", "134", "152", "191"]

EXCLUDE_CLEAN = set(Y_FLAGGED) | set(NO_FILES) | set(NO_DEMOGRAPHICS_LOW_TRIALS)
EXCLUDE_INCLUSIVE = set(V2_TRUE_EXCLUSIONS)


def find_raw_participant_ids(raw_dir):
    pattern_cont = re.compile(r"ContinuousData_(\d+)_.*\.bin$")
    ids = set()
    for fname in os.listdir(raw_dir):
        m = pattern_cont.match(fname)
        if m:
            ids.add(m.group(1))
    return ids


def main():
    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(str(msg))

    log("=== generate_participant_lists_v3.py ===")
    log("")

    raw_ids = find_raw_participant_ids(RAW_DATA_DIR)
    log(f"Raw participant IDs found on disk: {len(raw_ids)}")

    pcsv = pd.read_csv(PARTICIPANTS_CSV)
    id_col = next((c for c in pcsv.columns if "id" in c.lower()), None)
    age_col = next((c for c in pcsv.columns if "age" in c.lower()), None)
    log(f"participants.csv loaded, {len(pcsv)} rows. ID column: {id_col}, age column: {age_col}")
    log("")

    pcsv["_id_str"] = pd.to_numeric(pcsv[id_col], errors="coerce").dropna().astype(int).astype(str)

    def build_list(exclude_set, label):
        included_ids = sorted(raw_ids - exclude_set, key=lambda x: int(x))
        rows = []
        missing_age = []
        for pid in included_ids:
            match = pcsv[pcsv["_id_str"] == pid]
            if match.empty:
                missing_age.append(pid)
                continue
            age = match[age_col].values[0]
            if pd.isna(age):
                missing_age.append(pid)
                continue
            age_group = "Young" if age <= AGE_CUTOFF else "Older"
            rows.append({"subject_id": pid, "age": age, "age_group": age_group})

        df = pd.DataFrame(rows)
        out_path = os.path.join(OUT_DIR, f"participants_{label}.csv")
        df.to_csv(out_path, index=False)

        log(f"--- {label} ---")
        log(f"Raw IDs on disk: {len(raw_ids)}")
        log(f"Excluded (by design, this version): {len(exclude_set)} -> {sorted(exclude_set, key=lambda x: int(x))}")
        log(f"Remaining after exclusion: {len(included_ids)}")
        if missing_age:
            log(f"Further dropped, no valid age found in participants.csv: {len(missing_age)} -> {missing_age}")
        log(f"Final participant count written to {label} list: {len(df)}")
        if not df.empty:
            log(f"Young (<= {AGE_CUTOFF}): {(df['age_group'] == 'Young').sum()}")
            log(f"Older (> {AGE_CUTOFF}): {(df['age_group'] == 'Older').sum()}")
        log(f"Written to {out_path}")
        log("")
        return df

    build_list(EXCLUDE_CLEAN, "clean")
    build_list(EXCLUDE_INCLUSIVE, "inclusive")

    summary_path = os.path.join(REPO_ROOT, "results", "eda_v3", "generate_participant_lists_summary.txt")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w") as f:
        f.write("\n".join(log_lines))
    log(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
