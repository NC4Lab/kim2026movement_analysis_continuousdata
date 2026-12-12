"""
pipeline_v3_stage1b_timestamps.py

Stage 1b: raw data loading and phase splitting, enriched version.

This is a self-contained sibling to pipeline_v3_raw.py (Stage 1), not a
modification of it. Stage 1's output ({"follow": array, "point": array},
21 columns, no timestamps) is sufficient for ROCKET / shape-based features,
but Stage 2 handcrafted feature extraction needs real per-frame timestamps
to compute true rad/sec and mm/sec rates (rather than V2's per-frame rates,
which only made sense because V2 force-resampled every trial to a fixed
100 frames). It also needs the full event dict per trial for duration and
error features.

Differences from Stage 1:
    - Each frame vector has 15 columns: timestamp (epoch seconds) + HMD
      position/quaternion (7) + right controller position/quaternion (7).
      Left controller is excluded per Manu's instruction (July 2026),
      pending resolution of the controller tracking bug -- see
      Controller_Investigation_Summary.md and V3_LOG.md.
    - Each trial dict also stores "event", the full raw event dict from
      EventData_*.json, needed downstream for durations, errors, and
      difficulty (mazeCells length).
    - Participant 106 handling is identical to Stage 1: session 2 is used
      (11 valid trials), session 1 is discarded, since both sessions
      restart trial numbering at 0 and represent separate attempts at the
      same task rather than distinct trial sets.

Output: pickle, {participant_id: {trial_num: {"follow": array, "point": array, "event": dict}}}
    follow / point arrays have shape (n_frames_in_phase, 15).

Usage:
    python3 pipeline_v3/pipeline_v3_stage1b_timestamps.py participants_clean.csv
    python3 pipeline_v3/pipeline_v3_stage1b_timestamps.py participants_inclusive.csv

Run from the repository root.
"""

import argparse
import json
import pickle
from pathlib import Path
from datetime import datetime

import msgpack
import numpy as np
import pandas as pd

RAW_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data"

PRACTICE_TRIAL = 0

# Confirmed format: YYYY_MM_DD_HH_MM_SS.mmm
# Frame timestamps (from .bin) have a trailing 'Z', event timestamps
# (from .json) do not. Stripping 'Z' before parsing handles both.
TIMESTAMP_FORMAT = "%Y_%m_%d_%H_%M_%S.%f"


def parse_timestamp(ts):
    """Convert a raw timestamp string to a float epoch-seconds value."""
    ts = ts.rstrip("Z")
    return datetime.strptime(ts, TIMESTAMP_FORMAT).timestamp()


def load_participant_ids(participant_list_path):
    df = pd.read_csv(participant_list_path)

    id_col = None
    for candidate in ["participant_id", "Subject ID", "subject_id", "id", "ParticipantID"]:
        if candidate in df.columns:
            id_col = candidate
            break
    if id_col is None:
        id_col = df.columns[0]
        print(f"  Note: no recognized id column name found, using first column '{id_col}'")

    ids = pd.to_numeric(df[id_col], errors="raise").astype(int).tolist()
    return ids


def find_session_files(pid, raw_data_dir):
    """Find all ContinuousData/EventData file pairs for a participant,
    sorted chronologically by the timestamp embedded in the filename."""
    bin_files = sorted(raw_data_dir.glob(f"ContinuousData_{pid}_*.bin"))
    json_files = sorted(raw_data_dir.glob(f"EventData_{pid}_*.json"))

    if len(bin_files) != len(json_files):
        raise ValueError(
            f"Participant {pid}: mismatched bin/json file counts "
            f"({len(bin_files)} bin vs {len(json_files)} json)"
        )

    def ts_key(path, prefix):
        stem = path.stem
        marker = f"{prefix}_{pid}_"
        return stem[len(marker):] if stem.startswith(marker) else stem

    bin_sorted = sorted(bin_files, key=lambda p: ts_key(p, "ContinuousData"))
    json_sorted = sorted(json_files, key=lambda p: ts_key(p, "EventData"))

    return list(zip(bin_sorted, json_sorted))


def load_session_frames(bin_path):
    """Load frames from a ContinuousData .bin file. Confirmed structure:
    msgpack.unpackb returns a single-element list wrapping the actual
    list of frames, i.e. raw == [frames], not raw == frames directly."""
    with open(bin_path, "rb") as f:
        raw = msgpack.unpackb(f.read(), raw=False)

    if not (isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], list)):
        raise ValueError(
            f"Unexpected top-level structure in {bin_path}: "
            f"expected a single-element list wrapping the frame list, "
            f"got type={type(raw).__name__}, len={len(raw) if hasattr(raw, '__len__') else 'n/a'}"
        )

    return raw[0]


def load_session_events(json_path):
    with open(json_path) as f:
        data = json.load(f)
    return data["eventDataList"]


def frame_to_vector_with_ts(frame):
    """
    Flatten one frame [timestamp_str, pos_A, quat_A, pos_B, quat_B, pos_C, quat_C]
    into a flat list of 15 values: epoch-seconds timestamp, followed by
    HMD position/quaternion (A) and right controller position/quaternion (B).
    Left controller (C) is excluded per Manu's instruction (July 2026)
    pending resolution of the controller tracking bug -- see
    Controller_Investigation_Summary.md and V3_LOG.md.
    """
    ts, pos_a, quat_a, pos_b, quat_b, pos_c, quat_c = frame
    ts_epoch = parse_timestamp(ts)
    return [ts_epoch] + list(pos_a) + list(quat_a) + list(pos_b) + list(quat_b)


def split_session_trials(frames, events):
    """
    For one session's frames and events, split into Follow/Point phase
    arrays per trial, keeping timestamps and the full event dict.
    Trial 0 (practice) is excluded.

    Returns dict {trial_num: {"follow": np.ndarray, "point": np.ndarray, "event": dict}}
    where each array has shape (n_frames_in_phase, 15): timestamp + HMD (7) + right controller (7).
    """
    frame_vectors = np.array([frame_to_vector_with_ts(fr) for fr in frames])
    frame_timestamps = frame_vectors[:, 0]

    trials = {}
    for event in events:
        trial_num = event["trialNumber"]
        if trial_num == PRACTICE_TRIAL:
            continue

        t_start_maze = parse_timestamp(event["timestamp_startMaze"])
        t_touch_cone = parse_timestamp(event["timestamp_touchCone"])
        t_locate_cabin = parse_timestamp(event["timestamp_locateCabin"])

        follow_mask = (frame_timestamps >= t_start_maze) & (frame_timestamps < t_touch_cone)
        point_mask = (frame_timestamps >= t_touch_cone) & (frame_timestamps <= t_locate_cabin)

        trials[trial_num] = {
            "follow": frame_vectors[follow_mask],
            "point": frame_vectors[point_mask],
            "event": event,
        }

    return trials


def load_participant(pid, raw_data_dir):
    """
    Load and phase-split all trials for one participant, keeping timestamps
    and event metadata. Handles the single-session case directly, and the
    multi-session case (106) by selecting the session with the higher
    real trial count, matching Stage 1's decision (documented in V3_LOG.md):
    both sessions restart trial numbering at 0 and represent separate
    attempts at the same task, not distinct trial sets, so the session
    where the participant completed more of the task is used and the
    other is discarded.
    """
    session_pairs = find_session_files(pid, raw_data_dir)

    if len(session_pairs) == 0:
        raise FileNotFoundError(f"No ContinuousData/EventData files found for participant {pid}")

    if len(session_pairs) == 1:
        bin_path, json_path = session_pairs[0]
        frames = load_session_frames(bin_path)
        events = load_session_events(json_path)
        return split_session_trials(frames, events)

    print(f"  Participant {pid}: {len(session_pairs)} sessions found, selecting session with higher trial count")

    best_trials = None
    best_count = -1
    best_session_idx = None
    for i, (bin_path, json_path) in enumerate(session_pairs):
        frames = load_session_frames(bin_path)
        events = load_session_events(json_path)
        session_trials = split_session_trials(frames, events)
        print(f"    Session {i + 1}: {len(session_trials)} valid trials (excluding trial 0)")

        if len(session_trials) > best_count:
            best_count = len(session_trials)
            best_trials = session_trials
            best_session_idx = i

    print(f"    Using session {best_session_idx + 1}: {best_count} valid trials")
    return best_trials


def main(participant_list_path, output_path, raw_data_dir):
    raw_data_dir = Path(raw_data_dir)
    participant_ids = load_participant_ids(participant_list_path)
    print(f"Loaded {len(participant_ids)} participant ids from {participant_list_path}")

    all_data = {}
    for pid in participant_ids:
        print(f"Processing participant {pid}...")
        all_data[pid] = load_participant(pid, raw_data_dir)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(all_data, f)

    total_trials = sum(len(v) for v in all_data.values())
    print(f"\nSaved output to {output_path}")
    print(f"Total participants: {len(all_data)}, total trials: {total_trials}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V3 Stage 1b: raw data loading with timestamps and event metadata")
    parser.add_argument("participant_list", help="Path to participants_clean.csv or participants_inclusive.csv")
    parser.add_argument("--raw_data_dir", default=str(RAW_DATA_DIR), help="Directory containing raw .bin/.json files")
    parser.add_argument("--output", default=None, help="Output pickle path (default derived from participant list name)")
    args = parser.parse_args()

    if args.output is None:
        list_name = Path(args.participant_list).stem
        args.output = str(OUTPUT_DIR / f"stage1b_timestamps_{list_name}.pkl")

    main(args.participant_list, args.output, args.raw_data_dir)
