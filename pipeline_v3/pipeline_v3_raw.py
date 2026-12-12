"""
pipeline_v3_raw.py

Stage 1: raw data loading and phase splitting for pipeline V3.

Reads ContinuousData_*.bin (msgpack) and EventData_*.json directly per
participant, no normalization, no resampling, no averaging. Keeps all 21
raw values per frame (3 tracked objects x [position(3) + quaternion(4)]).

Excludes trial 0 (practice) for every participant.

Handles multi-session participants (e.g. participant 106) by splitting each
session independently against its own event file, then merging with trial
numbers offset so session 2's trials continue after session 1's, avoiding
collisions from both sessions restarting trial numbering at 0.

Usage:
    python3 pipeline_v3/pipeline_v3_raw.py participants_clean.csv
    python3 pipeline_v3/pipeline_v3_raw.py participants_inclusive.csv

Run from the repository root.
"""

import argparse
import json
import pickle
from pathlib import Path

import msgpack
import numpy as np
import pandas as pd
from datetime import datetime

RAW_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data"

PRACTICE_TRIAL = 0

# Confirmed format: YYYY_MM_DD_HH_MM_SS.mmm
# Frame timestamps (from .bin) have a trailing 'Z', event timestamps
# (from .json) do not. Stripping 'Z' before parsing handles both.
TIMESTAMP_FORMAT = "%Y_%m_%d_%H_%M_%S.%f"


def parse_timestamp(ts):
    """
    Convert a raw timestamp string (e.g. '2024_11_01_16_30_26.455' or
    '2024_11_01_16_26_16.342Z') to a float epoch-seconds value for
    numeric comparison across frame and event timestamps.
    """
    ts = ts.rstrip("Z")
    return datetime.strptime(ts, TIMESTAMP_FORMAT).timestamp()


def load_participant_ids(participant_list_path):
    """
    Read a participant list CSV (participants_clean.csv or
    participants_inclusive.csv) and return a list of integer participant ids.
    """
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
    """
    Find all ContinuousData/EventData file pairs for a participant, sorted
    chronologically by the timestamp embedded in the filename. Returns a
    list of (bin_path, json_path) tuples. Length 1 for a normal participant,
    length 2+ for a multi-session participant like 106.
    """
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
    """
    Load frames from a ContinuousData .bin file. Confirmed structure:
    msgpack.unpackb returns a single-element list wrapping the actual
    list of frames, i.e. raw == [frames], not raw == frames directly.
    """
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


def frame_to_vector(frame):
    """
    Flatten one frame [timestamp_str, pos_A, quat_A, pos_B, quat_B, pos_C, quat_C]
    into a flat list of 21 raw values (3 objects x (3 position + 4 quaternion)).
    Drops the timestamp itself, keeps everything else exactly as recorded.
    """
    _, pos_a, quat_a, pos_b, quat_b, pos_c, quat_c = frame
    return list(pos_a) + list(quat_a) + list(pos_b) + list(quat_b) + list(pos_c) + list(quat_c)


def split_session_trials(frames, events):
    """
    For one session's frames and events, split into Follow/Point phase
    arrays per trial. Trial 0 (practice) is excluded.

    Returns dict {trial_num: {"follow": np.ndarray, "point": np.ndarray}}
    where each array has shape (n_frames_in_phase, 21).
    """
    frame_timestamps = np.array([parse_timestamp(fr[0]) for fr in frames])
    frame_vectors = np.array([frame_to_vector(fr) for fr in frames])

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
        }

    return trials


def load_participant(pid, raw_data_dir):
    """
    Load and phase-split all trials for one participant. Handles the
    single-session case directly, and the multi-session case (e.g. 106)
    by merging sessions with trial numbers offset to avoid collisions.
    """
    session_pairs = find_session_files(pid, raw_data_dir)

    if len(session_pairs) == 0:
        raise FileNotFoundError(f"No ContinuousData/EventData files found for participant {pid}")

    if len(session_pairs) == 1:
        bin_path, json_path = session_pairs[0]
        frames = load_session_frames(bin_path)
        events = load_session_events(json_path)
        return split_session_trials(frames, events)

    # Multi-session participant (e.g. 106): sessions are not distinct trial
    # sets, both restart trial numbering at 0 and represent separate
    # attempts at the same task. The session with the higher real trial
    # count is the one where the participant completed more of the task,
    # so that session is used and the other is discarded.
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
    parser = argparse.ArgumentParser(description="V3 Stage 1: raw data loading and phase splitting")
    parser.add_argument("participant_list", help="Path to participants_clean.csv or participants_inclusive.csv")
    parser.add_argument("--raw_data_dir", default=str(RAW_DATA_DIR), help="Directory containing raw .bin/.json files")
    parser.add_argument("--output", default=None, help="Output pickle path (default derived from participant list name)")
    args = parser.parse_args()

    if args.output is None:
        list_name = Path(args.participant_list).stem
        args.output = str(OUTPUT_DIR / f"stage1_raw_{list_name}.pkl")

    main(args.participant_list, args.output, args.raw_data_dir)
