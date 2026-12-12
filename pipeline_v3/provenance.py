"""
Provenance recording for pipeline_v3 results.

Every script that produces a number cited in the manuscript writes a provenance
block alongside its metrics, so that a result file can be interrogated later
without reconstructing sample size from file timestamps.

Usage:
    from provenance import build_provenance
    prov = build_provenance(__file__, dataset_prov)
    # merge prov into the dict passed to save_results
"""

import os
import subprocess
from datetime import datetime, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(*args):
    try:
        return subprocess.check_output(
            ["git", "-C", REPO_ROOT, *args],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return None


def build_provenance(script_file, dataset_prov=None):
    """Assemble a provenance record.

    script_file: pass __file__ from the calling script.
    dataset_prov: the dict returned by dataset.verify().
    """
    sha = _git("rev-parse", "HEAD")

    # Dirty means "tracked code differs from HEAD". Untracked files and
    # anything under results/ are excluded: results are regenerated on every
    # run and several result directories are untracked, which would otherwise
    # make every run report dirty and render the flag meaningless.
    status = _git("status", "--porcelain", "--untracked-files=no",
                  "--", ".", ":(exclude)results") or ""
    dirty = bool(status.strip())

    prov = {
        "script": os.path.relpath(os.path.abspath(script_file), REPO_ROOT),
        "git_commit": sha,
        "git_dirty": dirty,
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if dataset_prov:
        prov["inputs"] = dataset_prov

    if dirty:
        print("[provenance] WARNING: uncommitted changes present; "
              "this result is not reproducible from git_commit alone.")

    return prov
