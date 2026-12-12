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
fusing the full 28-feature arm with MiniRocket reproduces the per-participant
probabilities in this file to within 1e-6. That check is what establishes that
the probability streams feeding the current fusion are the same streams the
earlier published fusion used.

No script in this repository regenerates this file, which is why it is committed
rather than produced.
