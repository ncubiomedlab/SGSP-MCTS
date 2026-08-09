# Release scope

## Included

- maintained policy-value network, loss, trainer, checkpoint save/resume, and
  model-state hashing;
- single-player PUCT, root exploration noise, subtree reuse, visit-policy
  targets, and single-site mutation environment;
- manuscript-timed post-mutation reward targets with an explicitly recorded
  prospective value transform, plus a labeled optional episode-final variant;
- missing-MIC handling, composite reward decomposition, and bundled n-gram KL
  calculation;
- one-shot and iterative collect-update-restart command-line workflows;
- strict JSONL schema, synthetic fixture, tests, CI, release validation, and
  file-level SHA-256 manifest;
- limited candidate/generated-sequence data and one retained legacy
  policy-value checkpoint.

## Excluded

- docking, molecular dynamics, structural-prioritization assets, wet-lab
  matrices, baseline figure intermediates, and visualization workspaces;
- complete HydrAMP, dbAMP, and DBAASP exports;
- third-party predictor distributions and auxiliary MIC-support weights whose
  release provenance was incomplete;
- the non-portable study-development source snapshot, which contained known
  logic defects, internal machine paths, missing dependencies, and inherited
  source that required separate licensing treatment.

These exclusions keep the repository focused on the reviewer-requested model
training and limited sequence data while avoiding unsupported scientific or
licensing claims.
