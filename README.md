# kim2026movement_analysis_continuousdata

Machine learning analysis of continuous head and controller movement recorded
during a virtual-reality spatial navigation task, classifying participants by
age group.

This is the continuous-data half of the analysis for Kim, Kaur and Madhav
(2026), "Movement during path integration discriminates age in a
virtual-reality navigation task". It covers the kinematic feature models, the
MiniRocket time-series model, their late fusion, the permutation tests, and the
manuscript figures.

## The two halves

The analysis is split across two repositories by data type:

- [kim2026movement_analysis_eventdata](https://github.com/NC4Lab/kim2026movement_analysis_eventdata)
  holds the event-data analyses: pointing error metrics, the GLMMs, and the
  variability analyses.
- This repository holds everything derived from the continuous per-frame
  movement traces.

They do not share an environment. That one is primarily R, this one is Python.

## What is here

    run_all.py                  single entry point, all stages
    requirements.txt            the packages the pipeline imports, pinned
    environment.yml             the exact conda environment, as exported
    data/                       empty; build_data fills it, see data/README.md
    pipeline_v3/                dataset definition, provenance, extraction
    pipeline_v3/models/         the SVM and MiniRocket model scripts
    pipeline_v3/analysis/       feature blocks, fusion, permutation, figures
    results/                    the published output of every stage, committed

## Quick start

    pip install -r requirements.txt
    python3 run_all.py --list
    python3 run_all.py --check

`--list` prints each stage, what it writes and roughly what it costs. `--check`
verifies the environment and the input files the selected stages need, prints
ALL PRESENT, and stops without running anything.

To rebuild the figures from the committed results, which needs no input data at
all:

    python3 run_all.py --only figures captions

To reproduce everything from the raw data deposited on Borealis
(https://doi.org/10.5683/SP4/UPKMRQ):

1. Download the Borealis deposit in its original file formats (Borealis also
   offers tab-delimited copies of the spreadsheet and CSV files, which will not
   work). The folder must hold `VR_Participant_Data.xlsx` and `vr_task_data/`.
2. Install the pinned packages: `pip install -r requirements.txt`.
3. Run every stage, pointing `--raw_dir` at that folder:

       python3 run_all.py --raw_dir /path/to/kim2026movement_vr_data_borealis

   On Windows, for example:

       python run_all.py --raw_dir C:\data\kim2026movement_vr_data_borealis

The first stage, `build_data`, builds the three derived input files in `data/`
from the raw logs in a few minutes, and checks their sha256 against the
reference values in `data/README.md`. Every later stage reads them from there.
`build_data` never overwrites files already in `data/` unless `--rebuild` is
given, and is skipped when they are present and no `--raw_dir` is given, so
after the first run

    python3 run_all.py --skip permutation

reruns the models and figures without rebuilding the inputs or running the
hours-long permutation stage.

To build only the inputs and check them:

    python3 run_all.py --only build_data --raw_dir /path/to/kim2026movement_vr_data_borealis

Note that the permutation stage draws 200 null permutations and runs for hours.
It checkpoints after each permutation, so an interrupted run resumes where it
stopped.

## Data

The data are not distributed in this repository. The raw data (the participant
spreadsheet and the Unity session logs) are deposited on Borealis,
https://doi.org/10.5683/SP4/UPKMRQ, and the `build_data` stage builds the three derived
input files from them.
`data/README.md` describes the deposit, the three derived files, their sha256
hashes, and which stage reads each one.

Built from the deposit, the participant list and the per-frame trace file are
byte-identical to the originals. The features file is not: the last digits of
some floating-point values differ, so it has a new checksum,
`950f631a5e303172c9aea10ff0ec036b42c9807fe1cdf960d2d75af282bbc63b`
(Python 3.10.20, pinned packages, Linux x86-64). Every number in the table
below reproduces from it.

Borealis converts uploaded spreadsheets and CSV files to tab-delimited copies.
Download the original file formats, or `build_data` will not find
`VR_Participant_Data.xlsx`.

The per-frame trace file is large, about 700 MB, and only the MiniRocket and
permutation stages read it.

## Results committed in this repository

`results/` holds the actual published output of every stage, so any number in
the paper can be checked without re-running a model. Two directories there are
inputs rather than outputs:

- `results/fusion_v3_intersection_units/ROCKET_SVM_nested_threshold_tsfix/` is
  a superseded fusion kept only as a guard. The fusion stage refuses to report
  a new number unless it reproduces this file's balanced accuracy, AUC,
  confusion matrix and per-participant labels, with probabilities within 0.01.
  It has a README of its own explaining this, and nothing in the paper cites it.
- `results/handcrafted_features_v3_intersection/SVM_tuned_nested_regularized/`
  is the tuned SVM run that the matched-threshold rescore reads.

## Reported results

N = 54 (33 younger, 21 older; older defined as age 55 or above), 16 trials per
participant, leave-one-participant-out cross-validation throughout. Labels come
from a leave-one-out Youden threshold derived from the other 53 participants'
held-out probabilities. AUC is threshold-free.

| Model | Features | BA | AUC | Younger | Older | p |
|---|---|---|---|---|---|---|
| Kinematic SVM | 20 | 80.7% | 0.854 | 25/33 | 18/21 | .015 |
| All-features SVM | 28 | 73.4% | 0.772 | 28/33 | 13/21 | not tested |
| MiniRocket | 14 channels | 65.2% | 0.827 | 21/33 | 14/21 | .080 |
| Late fusion | kinematic + MiniRocket | 82.0% | 0.860 | 29/33 | 16/21 | .005 |

The p values come from 200 label permutations, computed as (E+1)/(B+1). The
fusion value is the floor at B = 200, meaning no permutation reached the
observed score. A task-performance-only arm using the 8 spatial-error features
reached 38.3% BA and AUC 0.483, at chance; it is discussed in the text but is
not a table row and was not permutation tested.

## Caveats worth reading before citing anything

**The kinematic subset was selected after it outperformed the full set.** The
20-feature subset was identified by comparing held-out performance, which is
label-aware selection. The defence, stated in the manuscript, is that the split
is hypothesis-defined, only one partition was ever tested, and the permutation
tests held the subset fixed so they are unaffected. The 7.3-point gap over the
full set is about four participants at this sample size, and no test comparing
subsets was run, so the ordering is indicative. The AUC gap is threshold-free
and holds independently.

**MiniRocket has two balanced accuracies in this repository, and only one is
the paper's.** Scored at its own native threshold it reaches 74.5% BA; scored
at the matched leave-one-out Youden threshold used for every model in the table
it reaches 65.2%. The AUC is 0.827 either way. The table reports 65.2% because
all models in it are scored alike. The 74.5% figure appears in
`results/raw_timeseries_v3_intersection/ROCKET_tsfix/results.json` as that
stage's native output.

**One superseded script is present.** `rocket_v3_intersection.py` sliced its
input in a way that retained a timestamp column as a data channel, voiding its
own results. It is here only because the permutation test imports frame-handling
helpers from it, and it carries a banner saying so. The corrected model is the
`_tsfix` sibling.

**Feature naming.** Two feature names do not describe what the code computes.
`smoothness` is the rate of change of angular velocity, so angular acceleration
rather than jerk. `heading_drift` is the standard deviation of yaw, not
cumulative angular displacement. The manuscript reports angular quantities in
degrees while the code computes rates in radians; z-scoring is exactly
scale-invariant, so no reported number depends on the choice of unit.

## Provenance

Every results file carries a provenance block recording the script path, git
commit, working-tree dirty flag, sha256 of each input, run timestamp and sample
counts. Those blocks are nested differently depending on the file: some sit at
the top level under `provenance`, others under `model_params.provenance`, and
the figure set has its own `figures.provenance.json`.

The commits recorded in the committed results files are commits of the original
analysis repository, not of this one. Re-running a stage here will record this
repository's commit instead, which is expected and is why the published blocks
are committed as they stand.

`pipeline_v3/dataset.py` is the single source of truth for input paths and for
the locked sample constants. Every stage calls its `verify()`, which fails
loudly on the wrong sample rather than producing a plausible number from the
wrong file.
