# Superseded result, retained as a guard

This directory holds the 28-feature SVM plus MiniRocket late fusion that was the
headline model in an earlier version of this analysis: balanced accuracy 0.7965,
AUC 0.8456, confusion 29/4/6/15 at N = 54.

It is not a current result and nothing in the manuscript cites it. The reported
primary model is the 20-feature kinematic SVM, and the reported fusion combines
that kinematic arm with MiniRocket. Those live in
`results/feature_block_v3_tsfix/` and `results/fusion_kinematic_v3_tsfix/`.

It is kept for one reason. `pipeline_v3/analysis/fuse_kinematic_rocket_v3_tsfix.py`
reads `results.csv` here as a guard, and refuses to report any new number unless
fusing the full 28-feature arm with MiniRocket reproduces this file: the
balanced accuracy, AUC and confusion matrix above, the same predicted label for
every participant, and every per-participant probability to within 0.01. That
check is what establishes that the probability streams feeding the current
fusion are the same streams the earlier published fusion used.

The probabilities are not required to match exactly because inputs rebuilt from
the raw Borealis deposit on another platform give probabilities that differ in
about the fourth decimal place (largest seen: 4.2e-4), with identical metrics
and labels.

No script in this repository regenerates this file, which is why it is committed
rather than produced.
