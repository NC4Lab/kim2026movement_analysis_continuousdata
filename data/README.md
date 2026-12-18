# Input data

The data behind this analysis are not distributed in this repository. The raw
data are deposited on Borealis: https://doi.org/10.5683/SP4/UPKMRQ

Every analysis script resolves its inputs
through `pipeline_v3/dataset.py`, which expects the three derived files below
in this folder, under these exact names, and verifies the sample at load time.

## Building the files from the Borealis deposit

Download the deposit in its original file formats (Borealis also offers
tab-delimited copies of the spreadsheet and CSV files, which will not work
here). The deposit folder must contain:

    VR_Participant_Data.xlsx
    vr_task_data/ContinuousData_*.bin
    vr_task_data/EventData_*.json

Then, from the repository root:

    python3 run_all.py --only build_data --raw_dir /path/to/kim2026movement_vr_data_borealis

or pass `--raw_dir` to a full `python3 run_all.py` run. The `build_data` stage
runs `pipeline_v3/build_data_from_raw.py`, which:

1. writes `participants_intersection.csv` from the Demographics sheet of
   `VR_Participant_Data.xlsx`, dropping the eleven participants in
   `dataset.EXCLUSIONS`, and checks it is the locked sample;
2. runs `pipeline_v3/pipeline_v3_stage1b_timestamps.py` on `vr_task_data/`;
3. runs `pipeline_v3/pipeline_v3_features_units.py` on the Stage 1b output.

It takes a few minutes and needs `openpyxl` (in `requirements.txt`). It never
overwrites files already here unless `--rebuild` is given. When it finishes it
prints the sha256 of each file and says which reference value below it matches.

## Required files

`participants_intersection.csv`
The locked analysis sample: N = 54, 33 younger and 21 older, with older defined
as age 55 or above. Read by the kinematic SVM and MiniRocket arms.

`trial_features_v3_participants_intersection_units.csv`
Per-trial kinematic and spatial-error features for the locked sample, one row
per participant-trial (1,633 rows). Produced by
`pipeline_v3/pipeline_v3_features_units.py`. Read by the SVM arms.

`stage1b_timestamps_participants_intersection.pkl`
Per-frame head and controller traces segmented by trial phase, about 700 MB,
the input to the MiniRocket arm. Produced by
`pipeline_v3/pipeline_v3_stage1b_timestamps.py`.

## Checksums

"Published" is the hash recorded in the provenance block of each committed
results file, from the original analysis. "Built from Borealis" is the hash of
the file `build_data` produces from the deposit (Python 3.10.20, pinned
packages, Linux x86-64).

| File | Published sha256 | Built from Borealis |
|---|---|---|
| `participants_intersection.csv` | `ecf380d272112d9e34f69cdce9b1cacac51ae2709d630ba0fdccf88368c6feb4` | same |
| `stage1b_timestamps_participants_intersection.pkl` | `3c142d79fd7d24a58da2fe98d89761198b337f14e1962f523869e4b40c246fc3` | same |
| `trial_features_v3_participants_intersection_units.csv` | `dd89d143e130402a5ef31108082dfec0ca0b040eb2e363fab0c94cca04c63cc5` | `950f631a5e303172c9aea10ff0ec036b42c9807fe1cdf960d2d75af282bbc63b` |

The features file differs from the original only in the last digits of some
floating-point values. Every reported number reproduces from it: the
`feature_block` stage halts unless the full-28 arm reproduces BA 0.7338 / AUC
0.7720, and the `fusion` stage halts unless the published fusion's metrics and
labels reproduce. A build on another platform may give yet another features
hash for the same reason; the same two checks apply.

## Verifying by hand

From the repository root:

    shasum -a 256 data/*.csv data/*.pkl                  (macOS, Linux)
    certutil -hashfile data\participants_intersection.csv SHA256   (Windows)
