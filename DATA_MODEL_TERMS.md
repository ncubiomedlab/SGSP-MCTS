# Terms for bundled data and model artifacts

The MIT license in `LICENSE` applies to the original source code, tests,
configuration examples, schemas, and documentation in this repository. It
does not automatically apply to the retained study data or trained-model
artifacts listed below.

The following files are supplied for scholarly verification, non-commercial
research, peer review, and education. The SGSP-MCTS authors retain copyright
and any other applicable rights. Users may download, inspect, and analyze
these files with attribution to the associated manuscript. Unmodified copies
may be redistributed for those same purposes when this terms file, the model
card, and the original attribution remain attached; this includes ordinary
GitHub forks and mirrors of the complete repository. Modified versions,
redistribution outside those purposes, incorporation into a commercial
product, or use to train a commercial model requires written permission from
the corresponding authors.

- `models/policy_value_legacy/policy_value_net_batch_920.pth`
- `models/policy_value_legacy/frozen_action_projection_audit.json`
- `data/derived/high_activity_ngram_distribution.json`
- `data/study_subset/representative_candidate_evaluations.csv`
- `data/study_subset/generated_sequence_scores.csv`
- `data/study_subset/generated_sequences.fasta`

The three-record fixture under `data/examples/` is synthetic software-test
data and is covered by the MIT license.

The retained artifacts are provided without warranty. They do not include
third-party databases or model distributions such as HydrAMP, dbAMP, DBAASP,
AMPActiPred, HemoDL, ESMFold, or ESM-2. Users must obtain those
resources from their official providers and comply with their respective
terms. If a future archived release assigns a broader standard license to the
study artifacts, that release-specific statement supersedes this file only
for the assets it explicitly identifies.

Before the first public release, the repository owner must confirm that all
coauthors and applicable institutions authorize these terms and the public
disclosure of every enumerated artifact. Preparing this repository does not
substitute for that rights review.
