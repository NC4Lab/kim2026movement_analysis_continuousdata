"""
# SIBLING of pipeline_v3_features.py (Aug 2026): raw positions are Unity metres, not mm.
# Unit labels corrected and pause threshold retuned to 1.0 units/s. Committed original untouched.
pipeline_v3_features.py

Stage 2: handcrafted feature extraction for pipeline V3.

Consumes the output of pipeline_v3_stage1b_timestamps.py (per-frame
timestamps preserved, full event dict per trial). Computes the same
feature families as V2's pipeline_v2/feature_extraction/extract.py, but
adapted for un-resampled, variable-length, real-time data:

Key differences from V2:
    - Rate features (angular velocity, controller movement, smoothness)
      use true dt between consecutive frames (rad/sec, raw units/sec), instead
      of V2's per-frame rates, which only made sense because V2 force-
      resampled every trial to a fixed 100 frames.
    - No time-based feature scaling / "scale" factor. V2's scale
      correction existed only to undo the distortion introduced by
      resampling. Since V3 has no resampling, there is no distortion to
      correct, so this step and the "scale" feature are dropped entirely.
    - pause_count (V2: frames below a fixed 5mm/frame threshold) is
      replaced with pause_fraction: the time-weighted fraction of the
      phase duration where head velocity is below a per-phase threshold (Follow 1.0, Point 0.02 raw units/sec)
      (1.0 raw units/sec, chosen from the observed head-speed distribution).
      Time-weighted rather than frame-count-based since frame spacing is
      not uniform.
    - duration_s features use event timestamps directly (matching V2's
      approach), not frame array bounds.
    - Consecutive frames with identical (duplicate) timestamps are
      dropped before any dt-based computation, to avoid division by
      zero. Confirmed on real data as true duplicates (identical
      timestamp AND identical position/quaternion values), not distinct
      samples that happen to round to the same millisecond. See
      V3_LOG.md.

Rigid body identity confirmed via Unity source (DataSaveManager.cs, see
Controller_Investigation_Summary.md):
    object A = HMD / head
    object B = right controller
    object C = left controller (excluded from this pipeline)
Left controller data is excluded per Manu's explicit instruction (July
2026), pending resolution of a controller tracking bug where all three
rigid bodies show sub-"mm" separation. RESOLVED Aug 2026: units are metres, separation is ~0.5 m. See
Controller_Investigation_Summary.md and V3_LOG.md for full details.
Frame vectors from Stage 1b now have 15 columns (timestamp + HMD 7 +
right controller 7) rather than 22.

Output: CSV, one row per trial, mirroring V2's trial_features.csv layout
minus the scale-related columns.

Usage:
    python3 pipeline_v3/pipeline_v3_features.py data/stage1b_timestamps_participants_clean.pkl
    python3 pipeline_v3/pipeline_v3_features.py data/stage1b_timestamps_participants_inclusive.pkl

Run from the repository root.
"""

import argparse
import pickle
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data"

# Frame vector column layout (15 columns): timestamp + HMD (7) + right controller (7).
# Left controller excluded -- see Controller_Investigation_Summary.md.
TS = 0
POS_A = slice(1, 4)    # HMD / head position (raw Unity units, metres)
QUAT_A = slice(4, 8)   # HMD / head quaternion (x, y, z, w)
POS_B = slice(8, 11)   # right controller position (raw Unity units, metres)
QUAT_B = slice(11, 15)  # right controller quaternion (unused)

# Head speed is bimodal. Low mode is physical head motion, extending to ~0.65 units/s.
# High mode is displacement-driven: single-frame position jumps of ~3 m median at normal
# frame times (dt at these samples is 0.013 s vs 0.015 s overall), giving apparent speeds
# with p95 154, p99 161, max 742 units/s. Not a configured translation speed; the modality
# producing these jumps is unconfirmed. See results/diagnostics_v3/speed_tail/.
# The gap between modes is near-empty and 1.0 units/s sits in it. The old 250 units/s value
# (mislabelled mm/s) was above all movement and made pause_fraction 1.0 for every trial.
# The 1.0 units/s threshold is not independently validated; it is chosen to sit in the gap.
PAUSE_THRESHOLD_FOLLOW_UNITS_S = 1.0
# Point phase has no locomotion; head speed is a single continuous mode from
# 0 to ~0.3 units/s (pooled median 0.019 across N=54). With no natural gap,
# the threshold is set at 0.02 units/s (2 cm/s, the pooled median) so
# point_pause_fraction measures head stillness while pointing.
PAUSE_THRESHOLD_POINT_UNITS_S = 0.02

TIMESTAMP_FORMAT = "%Y_%m_%d_%H_%M_%S.%f"


def parse_timestamp(ts_str):
    ts_str = ts_str.rstrip("Z")
    return datetime.strptime(ts_str, TIMESTAMP_FORMAT).timestamp()


def phase_duration(event, start_key, end_key):
    try:
        t_start = parse_timestamp(event[start_key])
        t_end = parse_timestamp(event[end_key])
        duration = t_end - t_start
        return duration if duration > 0 else None
    except (KeyError, ValueError, TypeError):
        return None


def dedupe_consecutive_timestamps(segment):
    """
    Drop consecutive frames with identical timestamps, keeping the first
    occurrence. Confirmed on real data these are true duplicate frames
    (identical timestamp and identical position/quaternion values), most
    likely extra logging ticks before tracked motion begins.
    """
    if len(segment) < 2:
        return segment
    ts = segment[:, TS]
    keep_mask = np.concatenate([[True], np.diff(ts) != 0])
    return segment[keep_mask]


def compute_motion_features(segment, pause_threshold=PAUSE_THRESHOLD_FOLLOW_UNITS_S):
    """
    Compute motion features from a deduplicated (n_frames, 15) segment
    using true per-frame dt for all rate-based features.

    Returns a dict of feature values, or None values if the segment is
    too short to compute meaningful rates (fewer than 2 frames).
    """
    empty_result = {
        "mean_ang_vel": None,
        "max_ang_vel": None,
        "heading_drift": None,
        "heading_range": None,
        "smoothness": None,
        "pause_fraction": None,
        "path_length": None,
        "mean_ctrl_movement": None,
    }

    if len(segment) < 2:
        return empty_result

    ts = segment[:, TS]
    pos_head = segment[:, POS_A]
    quat_head = segment[:, QUAT_A]
    pos_rc = segment[:, POS_B]   # right controller (was mislabeled pos_lc)

    dt = np.diff(ts)
    # dt should be strictly positive after deduplication; guard anyway
    # rather than assume, since dividing by zero would silently produce inf.
    safe_dt = np.where(dt > 0, dt, np.nan)

    # --- angular velocity (rad/sec) ---
    rots = Rotation.from_quat(quat_head)
    rel_rots = rots[1:] * rots[:-1].inv()
    ang_disp = rel_rots.magnitude()  # radians, one value per frame gap
    ang_vel = ang_disp / safe_dt     # rad/sec

    valid_ang_vel = ang_vel[~np.isnan(ang_vel)]
    mean_ang_vel = float(np.mean(valid_ang_vel)) if len(valid_ang_vel) else None
    max_ang_vel = float(np.max(valid_ang_vel)) if len(valid_ang_vel) else None

    # --- heading drift / range (degrees, shape features, not rates) ---
    euler = rots.as_euler("yxz", degrees=True)
    yaw = euler[:, 0]
    heading_drift = float(np.std(yaw))
    heading_range = float(np.max(yaw) - np.min(yaw))

    # --- smoothness: jerk, rate of change of angular velocity (rad/sec^2) ---
    if len(ang_vel) >= 2:
        ts_ang_vel = ts[1:]  # timestamps associated with each ang_vel value
        dt_jerk = np.diff(ts_ang_vel)
        safe_dt_jerk = np.where(dt_jerk > 0, dt_jerk, np.nan)
        jerk = np.diff(ang_vel) / safe_dt_jerk
        valid_jerk = jerk[~np.isnan(jerk)]
        smoothness = float(np.mean(np.abs(valid_jerk))) if len(valid_jerk) else None
    else:
        smoothness = None

    # --- path length (raw units, unscaled shape feature) ---
    disp = np.linalg.norm(np.diff(pos_head, axis=0), axis=1)
    path_length = float(np.sum(disp))

    # --- pause_fraction: time-weighted fraction of duration below velocity threshold ---
    head_vel = disp / safe_dt  # raw units/sec
    valid_mask = ~np.isnan(head_vel)
    total_time = float(np.sum(dt[valid_mask]))
    if total_time > 0:
        paused_time = float(np.sum(dt[valid_mask][head_vel[valid_mask] < pause_threshold]))
        pause_fraction = paused_time / total_time
    else:
        pause_fraction = None

    # --- controller movement (raw units/sec), right controller, per Manu's instruction ---
    rc_disp = np.linalg.norm(np.diff(pos_rc, axis=0), axis=1)
    rc_vel = rc_disp / safe_dt
    valid_rc_vel = rc_vel[~np.isnan(rc_vel)]
    mean_ctrl_movement = float(np.mean(valid_rc_vel)) if len(valid_rc_vel) else None

    return {
        "mean_ang_vel": mean_ang_vel,
        "max_ang_vel": max_ang_vel,
        "heading_drift": heading_drift,
        "heading_range": heading_range,
        "smoothness": smoothness,
        "pause_fraction": pause_fraction,
        "path_length": path_length,
        "mean_ctrl_movement": mean_ctrl_movement,
    }


def compute_error_features(event):
    def safe_get(key):
        val = event.get(key)
        return float(val) if val is not None else None

    dist_start = safe_get("distanceErrorOfStartPosition")
    angle_start = safe_get("AngleErrorOfStartPosition")
    dist_lighthouse = safe_get("distanceErrorOfLightHousePosition")
    angle_lighthouse = safe_get("AngleErrorOfLightHousePosition")
    dist_cabin = safe_get("distanceErrorOfCabinPosition")
    angle_cabin = safe_get("AngleErrorOfCabinPosition")

    dist_vals = [v for v in [dist_start, dist_lighthouse, dist_cabin] if v is not None]
    angle_vals = [v for v in [angle_start, angle_lighthouse, angle_cabin] if v is not None]

    return {
        "error_distance_start": dist_start,
        "error_angle_start": angle_start,
        "error_distance_lighthouse": dist_lighthouse,
        "error_angle_lighthouse": angle_lighthouse,
        "error_distance_cabin": dist_cabin,
        "error_angle_cabin": angle_cabin,
        "mean_distance_error": float(np.mean(dist_vals)) if dist_vals else None,
        "mean_angle_error": float(np.mean(angle_vals)) if angle_vals else None,
    }


def extract_all(stage1b_data, verbose=True):
    rows = []
    n_failed = 0

    for pid, pid_trials in sorted(stage1b_data.items()):
        for trial_num, trial in sorted(pid_trials.items()):
            event = trial["event"]

            try:
                follow_dedup = dedupe_consecutive_timestamps(trial["follow"])
                point_dedup = dedupe_consecutive_timestamps(trial["point"])

                follow_feats = compute_motion_features(follow_dedup, PAUSE_THRESHOLD_FOLLOW_UNITS_S)
                point_feats = compute_motion_features(point_dedup, PAUSE_THRESHOLD_POINT_UNITS_S)
            except Exception as e:
                if verbose:
                    print(f"  [{pid}] trial {trial_num} failed: {e}")
                n_failed += 1
                continue

            follow_duration_s = phase_duration(event, "timestamp_startMaze", "timestamp_touchCone")
            point_duration_s = phase_duration(event, "timestamp_touchCone", "timestamp_locateCabin")
            locate_start_duration_s = phase_duration(event, "timestamp_touchCone", "timestamp_locateStart")
            locate_lighthouse_duration_s = phase_duration(event, "timestamp_locateStart", "timestamp_locateLightHouse")
            locate_cabin_duration_s = phase_duration(event, "timestamp_locateLightHouse", "timestamp_locateCabin")

            difficulty = len(event["mazeCells"]) if "mazeCells" in event else None

            error_feats = compute_error_features(event)

            row = {
                "participant_id": pid,
                "trial_number": trial_num,
                "difficulty": difficulty,
            }
            for k, v in follow_feats.items():
                row[f"follow_{k}"] = v
            row["follow_duration_s"] = follow_duration_s

            for k, v in point_feats.items():
                row[f"point_{k}"] = v
            row["point_duration_s"] = point_duration_s

            row["locate_start_duration_s"] = locate_start_duration_s
            row["locate_lighthouse_duration_s"] = locate_lighthouse_duration_s
            row["locate_cabin_duration_s"] = locate_cabin_duration_s

            row.update(error_feats)

            rows.append(row)

    if verbose and n_failed:
        print(f"[extract] {n_failed} trials failed and were skipped")

    df = pd.DataFrame(rows)

    meta_cols = ["participant_id", "trial_number", "difficulty"]
    follow_cols = [c for c in df.columns if c.startswith("follow_")]
    point_cols = [c for c in df.columns if c.startswith("point_")]
    locate_cols = [c for c in df.columns if c.startswith("locate_")]
    error_cols = [c for c in df.columns if c.startswith("error_") or c.startswith("mean_")]

    ordered = meta_cols + follow_cols + point_cols + locate_cols + error_cols
    df = df[[c for c in ordered if c in df.columns]]

    return df


def main(stage1b_pickle_path, output_path):
    with open(stage1b_pickle_path, "rb") as f:
        stage1b_data = pickle.load(f)

    n_participants = len(stage1b_data)
    n_trials = sum(len(v) for v in stage1b_data.values())
    print(f"Loaded {n_participants} participants, {n_trials} trials from {stage1b_pickle_path}")

    df = extract_all(stage1b_data, verbose=True)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Explicit "\n" so the file, and its sha256, is the same on Windows as on
    # macOS and Linux (pandas otherwise uses os.linesep).
    df.to_csv(output_path, index=False, lineterminator="\n")

    print(f"\nSaved output to {output_path}")
    print(f"Rows: {len(df)}, columns: {len(df.columns)}")
    print(f"Columns: {list(df.columns)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V3 Stage 2: handcrafted feature extraction")
    parser.add_argument("stage1b_pickle", help="Path to stage1b_timestamps_*.pkl from Stage 1b")
    parser.add_argument("--output", default=None, help="Output CSV path (default derived from input pickle name)")
    args = parser.parse_args()

    if args.output is None:
        stem = Path(args.stage1b_pickle).stem.replace("stage1b_timestamps_", "")
        args.output = str(OUTPUT_DIR / f"trial_features_v3_{stem}.csv")

    main(args.stage1b_pickle, args.output)
