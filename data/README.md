# Limited data

## Scientific subset

- `derived/high_activity_ngram_distribution.json`: retained 1--3-gram
  distribution used by the KL-divergence reward component. The source peptide
  identifiers and generation script were not retained, so this is a derived
  input rather than a rebuildable raw dataset.
- `study_subset/representative_candidate_evaluations.csv`: 1,499 unique
  24-residue candidates. In this legacy table, the column named `loss` is the
  positive reconstructed scalar reward and `fitness = -loss`. The rows do not
  contain MCTS visit policies and cannot train the policy head by themselves.
- `study_subset/generated_sequences.fasta`: 203 unique sequences with IDs
  aligned to the score CSV (`SGSP_0001`--`SGSP_0203`).
- `study_subset/generated_sequence_scores.csv`: the same 203 sequences in the
  same order, with the two MIC predictions, pLDDT, the retained legacy-reported
  toxicity/hemolysis score, n-gram KL,
  three consensus predictors, weighted consensus, and an explicit strict
  prefilter flag.

## Software-test data

`examples/policy_value_training_fixture.jsonl` contains three synthetic
four-residue examples from one synthetic episode using the explicitly labeled
`episode_final_reward` variant. The maintained collector defaults to
`post_action_reward`, which follows the manuscript's target timing while using
an explicitly recorded prospective value transform. The fixture exists solely to
test loading, target-mode validation, network training, and checkpointing and
must not be used as scientific evidence.

No full database exports or downstream structural-analysis data are included.
