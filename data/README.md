# Input data

The data behind this analysis are not distributed in this repository. They are
available from the corresponding author on reasonable request.

Place the three files below directly in this folder, under these exact names.
Every analysis script resolves its inputs through `pipeline/dataset.py`, which
expects them here and verifies the sample at load time.

## Required files

`participants_intersection.csv`
The locked analysis sample: N = 54, 33 younger and 21 older, with older defined
as age 55 or above. Read by the kinematic SVM and MiniRocket arms.
sha256 `ecf380d272112d9e34f69cdce9b1cacac51ae2709d630ba0fdccf88368c6feb4`

`trial_features_v3_participants_intersection_units.csv`
Per-trial kinematic and spatial-error features for the locked sample, one row
per participant-trial. Produced by `pipeline/pipeline_v3_features_units.py`.
sha256 `dd89d143e130402a5ef31108082dfec0ca0b040eb2e363fab0c94cca04c63cc5`

`stage1b_timestamps_participants_intersection.pkl`
Per-frame head and controller traces segmented by trial phase, the input to the
MiniRocket arm. Produced by `pipeline/pipeline_v3_stage1b_timestamps.py`.
sha256 `3c142d79fd7d24a58da2fe98d89761198b337f14e1962f523869e4b40c246fc3`

## Raw session logs

The raw Unity session logs (`ContinuousData_*.bin` and `EventData_*.json`) are
not distributed. The extraction scripts that read them are included for
transparency, but every result in the manuscript reproduces from the three
files above without them.

## Verifying

Run this from the repository root. The three hashes must match the values
listed above, which are the same hashes recorded in the provenance block of
each published results file.

    shasum -a 256 data/*.csv data/*.pkl
