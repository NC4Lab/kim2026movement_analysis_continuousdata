"""
Shared threshold rule for the matched-threshold rescore.

youden_threshold() is the per-fold Youden rule used by the late-fusion model:
the ROC threshold that maximises sensitivity + specificity - 1. The original
analysis repository kept it in pipeline_v3/models/fusion/late_fusion_v3_tsfix_prov.py,
which is not part of this repository. This copy is identical to the
youden_threshold() in pipeline_v3/analysis/permutation_test_fusion_v3_tsfix_strlabel.py,
whose docstring records that it reproduces that module's fusion statistic
exactly. Re-running matched_threshold_arms_v3_tsfix.py with it reproduces the
committed results/threshold_matched_arms_v3_tsfix/ output exactly.
"""

import numpy as np
from sklearn.metrics import roc_curve


def youden_threshold(true_labels, probs):
    fpr, tpr, thresholds = roc_curve(true_labels, probs)
    j = tpr + (1 - fpr) - 1
    return float(thresholds[np.argmax(j)])
