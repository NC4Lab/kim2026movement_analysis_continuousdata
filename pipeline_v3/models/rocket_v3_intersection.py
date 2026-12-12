# SUPERSEDED SCRIPT. DO NOT RUN THIS FILE.
#
# This module's own ROCKET path slices follow[:, :14], which keeps column 0, an
# absolute Unix epoch timestamp, as one of the 14 data channels. Every result it
# produced is voided for that reason, and none of them is cited in the paper.
#
# It is present in this repository for one reason only: the permutation test
# imports four helpers and one constant from it that are unaffected by the
# slicing bug (dedupe_frames, build_nested_df, aggregate_to_participant,
# CHANNEL_NAMES, TRIAL_CUTOFF). Those importers do their own correct slicing.
#
# The corrected model is rocket_v3_intersection_tsfix.py, which slices
# follow[:, 1:15]. That is the script behind the reported MiniRocket arm.
"""
pipeline_v3/models/rocket_v3_intersection.py

ROCKET (MiniRocketMultivariateVariable) on raw HMD + right controller
time series. Follow phase only, trial_number <= TRIAL_NUMBER_MAX (16), 14 channels/frame
(no dt channel). Left controller excluded per Manu's instruction (July
2026), pending resolution of a controller tracking bug -- see
Controller_Investigation_Summary.md and V3_LOG.md.

Confirmed schema (from stage1b_timestamps_participants_intersection.pkl):
data[participant_id][trial_number] = {
    'follow': np.ndarray (n_frames, 15),  # 14 channels + timestamp col
    'point':  np.ndarray (n_frames, 15),
    'event':  dict (trial metadata, not used here)
}

run_lopo from utils.py is NOT reused directly (ROCKET must fit per fold,
see chat note); compute_metrics and save_results ARE reused unmodified.

All input paths come from pipeline_v3/dataset.py. Do not add path literals here.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sktime.transformations.panel.rocket import MiniRocketMultivariateVariable
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import sys
sys.path.append('pipeline_v2/models')
sys.path.append('pipeline_v3')
from utils import compute_metrics, save_results
import dataset
from provenance import build_provenance

STAGE1B_PICKLE = dataset.STAGE1B_PATH
PARTICIPANTS_CSV = dataset.PARTICIPANTS_PATH
# Cutoff sourced from dataset.py (single source of truth). Override for the
# sensitivity arm without editing code:  VR_TRIAL_CUTOFF=10 python3 <script>
TRIAL_CUTOFF = int(os.environ.get("VR_TRIAL_CUTOFF", dataset.TRIAL_NUMBER_MAX))

# rb_A = HMD, rb_B = right controller. Left controller (rb_C) excluded
# per Manu's instruction -- see Controller_Investigation_Summary.md.
CHANNEL_NAMES = [f'rb_A_{c}' for c in ['x','y','z','qx','qy','qz','qw']] + \
                [f'rb_B_{c}' for c in ['x','y','z','qx','qy','qz','qw']]


def dedupe_frames(frames):
    """Drop consecutive identical frames (confirmed not rounding collisions,
    same logic as Stage 2)."""
    keep = [0]
    for i in range(1, len(frames)):
        if not np.array_equal(frames[i], frames[i - 1]):
            keep.append(i)
    return frames[keep]


def build_nested_df(trials):
    """
    trials: list of dicts with keys participant_id, trial_number, channels
            (each 'channels' is an (n_frames, 14) array, Follow phase, deduped)
    Returns nested DataFrame (sktime nested_univ format) + metadata.
    """
    rows = []
    meta = []
    for t in trials:
        row = {}
        for i, ch_name in enumerate(CHANNEL_NAMES):
            row[ch_name] = pd.Series(t['channels'][:, i])
        rows.append(row)
        meta.append((t['participant_id'], t['trial_number']))
    nested = pd.DataFrame(rows)
    meta_df = pd.DataFrame(meta, columns=['participant_id', 'trial_number'])
    return nested, meta_df


def aggregate_to_participant(features, participant_ids):
    df = pd.DataFrame(features)
    df['participant_id'] = participant_ids
    return df.groupby('participant_id').mean()


def main():
    with open(STAGE1B_PICKLE, 'rb') as f:
        stage1b = pickle.load(f)

    participants_df = pd.read_csv(PARTICIPANTS_CSV)
    dataset_prov = dataset.verify(participants_df, inputs=["participants", "stage1b"])
    valid_ids = set(participants_df['subject_id'])
    label_map = dict(zip(participants_df['subject_id'], participants_df['age_group']))

    trials = []
    for pid, trial_dict in stage1b.items():
        if pid not in valid_ids:
            continue
        for trial_num, trial_data in trial_dict.items():
            if trial_num > TRIAL_CUTOFF:
                continue
            follow_arr = trial_data['follow'][:, :14]  # drop timestamp col, left controller already excluded upstream
            channels = dedupe_frames(follow_arr)
            if len(channels) == 0:
                continue
            trials.append({
                'participant_id': pid,
                'trial_number': trial_num,
                'channels': channels,
            })

    nested_X, meta = build_nested_df(trials)
    participant_ids = meta['participant_id'].values
    unique_pids = np.unique(participant_ids)

    all_true, all_pred, all_proba = [], [], []
    per_fold = []

    print(f"Starting LOPO-CV: {len(unique_pids)} folds total", flush=True)

    for i, held_out in enumerate(unique_pids):
        print(f"Fold {i+1}/{len(unique_pids)}: held out participant {held_out}", flush=True)
        train_mask = participant_ids != held_out
        test_mask = participant_ids == held_out

        rocket = MiniRocketMultivariateVariable(random_state=42)
        rocket.fit(nested_X.iloc[train_mask])

        train_feat = rocket.transform(nested_X.iloc[train_mask])
        test_feat = rocket.transform(nested_X.iloc[test_mask])

        train_agg = aggregate_to_participant(train_feat.values, participant_ids[train_mask])
        test_agg = aggregate_to_participant(test_feat.values, participant_ids[test_mask])

        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(train_agg.values)
        test_scaled = scaler.transform(test_agg.values)

        train_labels = [label_map[pid] for pid in train_agg.index]

        clf = SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=42)
        clf.fit(train_scaled, train_labels)

        pred = clf.predict(test_scaled)
        proba = clf.predict_proba(test_scaled)
        older_idx = list(clf.classes_).index('Older')

        # convert string labels to 0/1 int convention (0=Young, 1=Older),
        # matching run_lopo's encoding in pipeline_v2/models/utils.py
        true_label = 1 if label_map[held_out] == 'Older' else 0
        pred_label = 1 if pred[0] == 'Older' else 0

        fold_proba = proba[:, older_idx]

        all_true.append(true_label)
        all_pred.append(pred_label)
        all_proba.extend(fold_proba)

        per_fold.append({
            "participant_id": int(held_out),
            "true": true_label,
            "pred": pred_label,
            "probability": float(fold_proba[0]),
        })

    lopo_output = {
        'labels': all_true,
        'predictions': all_pred,
        'probabilities': all_proba,
        'per_fold': per_fold,
    }
    metrics = compute_metrics(all_true, all_pred, all_proba)

    model_params = {
        'kernel': 'rbf',
        'class_weight': 'balanced',
        'trial_cutoff': TRIAL_CUTOFF,
        'n_channels': len(CHANNEL_NAMES),
        'provenance': build_provenance(__file__, dataset_prov),
    }

    save_results(
        track='raw_timeseries_v3_intersection',
        model_name=dataset.model_name_for_cutoff('ROCKET', TRIAL_CUTOFF),
        lopo_output=lopo_output,
        metrics=metrics,
        model_params=model_params,
    )


if __name__ == '__main__':
    main()
