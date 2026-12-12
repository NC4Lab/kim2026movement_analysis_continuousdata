"""
Canonical dataset definition for pipeline_v3.

Single source of truth for the locked analysis sample. No other script in this
repo may contain a data path literal. Import from here instead:

    from dataset import FEATURES_PATH, PARTICIPANTS_PATH, STAGE1B_PATH, verify

Any script that reports a number in the manuscript must call verify() at load
time. verify() fails loudly on the wrong sample rather than silently producing
a plausible number from the wrong file.

Locked sample (2026-08-30): N=54 intersection, age cutoff >=55.
"""

import os
import hashlib

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- Canonical inputs -------------------------------------------------------

PARTICIPANTS_PATH = os.path.join(
    REPO_ROOT, "data", "participants_intersection.csv"
)
FEATURES_PATH = os.path.join(
    REPO_ROOT, "data",
    "trial_features_v3_participants_intersection_units.csv"
)
STAGE1B_PATH = os.path.join(
    REPO_ROOT, "data",
    "stage1b_timestamps_participants_intersection.pkl"
)
STAGE1B_3BODY_PATH = os.path.join(
    REPO_ROOT, "data",
    "stage1b_3body_participants_intersection.pkl"
)

RESULTS_DIR = os.path.join(REPO_ROOT, "results")

# --- Locked sample constants ------------------------------------------------

EXPECTED_N = 54
EXPECTED_N_YOUNGER = 33
EXPECTED_N_OLDER = 21
AGE_CUTOFF = 55          # older = age >= AGE_CUTOFF
# Trial cutoff. Verified by hand 2026-08-31 (see V3_LOG.md): the minimum
# completed trial count across the locked 54 is 16, and all 54 reach it, so 16
# is the largest cutoff at which every participant contributes an equal number
# of trials. Cutoff 10 retained 540/1633 rows (33%); 16 retains 864 (53%).
# Every canonical model script imports this constant. Do not redefine it
# locally: a duplicated cutoff is how the earlier sample-mismatch bugs happened.
TRIAL_NUMBER_MAX = 16

# Previous value, kept for the sensitivity comparison arm.
TRIAL_NUMBER_MAX_SENSITIVITY = 10

EXCLUSIONS = [108, 109, 116, 118, 129, 134, 152, 159, 191, 199, 106]


def model_name_for_cutoff(base_name, cutoff):
    """Namespace a results directory by trial cutoff.

    save_results() writes to results/<track>/<model_name>/results.json with no
    cutoff in the path, so two cutoffs cannot coexist on disk: the second run
    silently overwrites the first. Canonical cutoff keeps the bare name so
    existing paths and any downstream references stay valid; every other cutoff
    gets a suffix.

        model_name_for_cutoff("ROCKET", 16) -> "ROCKET"
        model_name_for_cutoff("ROCKET", 10) -> "ROCKET_cutoff10"
    """
    if int(cutoff) == TRIAL_NUMBER_MAX:
        return base_name
    return f"{base_name}_cutoff{int(cutoff)}"


def sha256(path, _bufsize=1 << 20):
    """Content hash of a file, for provenance records."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(_bufsize)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify(participants_df=None, inputs=None, verbose=True):
    """Assert the canonical inputs exist and the sample is the locked one.

    Pass the loaded participants dataframe to also check N and class balance.
    inputs: which canonical files this script actually consumes; defaults to
    ["participants", "features"]. ROCKET should pass ["participants", "stage1b"].
    Returns a provenance dict for embedding in results.
    """
    if inputs is None:
        inputs = ["participants", "features"]

    paths = {
        "participants": PARTICIPANTS_PATH,
        "features": FEATURES_PATH,
        "stage1b": STAGE1B_PATH,
        "stage1b_3body": STAGE1B_3BODY_PATH,
    }

    prov = {}
    for name in inputs:
        path = paths[name]
        if not os.path.exists(path):
            raise FileNotFoundError(f"Canonical {name} file missing: {path}")
        rec = {"path": os.path.relpath(path, REPO_ROOT)}
        # .pkl stage files are gitignored and ~700MB-1GB; hashing them on every
        # run is prohibitively slow, so record size and mtime instead.
        if path.endswith(".pkl"):
            st = os.stat(path)
            rec["bytes"] = st.st_size
            rec["mtime"] = int(st.st_mtime)
            rec["note"] = "gitignored, not content-hashed (size >500MB)"
        else:
            rec["sha256"] = sha256(path)
        prov[name] = rec

    if participants_df is not None:
        n = len(participants_df)
        if n != EXPECTED_N:
            raise AssertionError(
                f"Wrong sample: N={n}, expected {EXPECTED_N}. "
                f"Check the participant list being loaded."
            )
        prov["n"] = n

        if "age" in participants_df.columns:
            older = int((participants_df["age"] >= AGE_CUTOFF).sum())
            younger = n - older
            if (older, younger) != (EXPECTED_N_OLDER, EXPECTED_N_YOUNGER):
                raise AssertionError(
                    f"Wrong class balance: older={older}, younger={younger}; "
                    f"expected {EXPECTED_N_OLDER}/{EXPECTED_N_YOUNGER}."
                )
            prov["n_older"] = older
            prov["n_younger"] = younger

        if verbose:
            print(f"[dataset] verified N={n} "
                  f"({prov.get('n_younger', '?')} younger / "
                  f"{prov.get('n_older', '?')} older, cutoff>={AGE_CUTOFF})")

    return prov
