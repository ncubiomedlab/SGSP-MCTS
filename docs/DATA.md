# Limited data and provenance

This repository releases a limited, machine-readable subset of the study
working materials. It does not redistribute HydrAMP, dbAMP, DBAASP, or the
training corpora of external predictors.

## Artifact inventory

| File | Rows or records | Sequence length | Intended use |
|---|---:|---:|---|
| `data/study_subset/representative_candidate_evaluations.csv` | 1,499 unique candidates | 24 | Inspect retained candidate scores and verify the reconstructed reward |
| `data/study_subset/generated_sequence_scores.csv` | 203 unique sequences | 201 at 23 aa; 2 at 37 aa | Inspect an available generated-sequence subset and its retained scores |
| `data/study_subset/generated_sequences.fasta` | 203 | Same as score CSV | Sequence-oriented access; IDs and order match the CSV |
| `data/derived/high_activity_ngram_distribution.json` | 20/400/6,614 entries for orders 1/2/3 | Not applicable | Compute the KL-divergence reward term |
| `data/examples/policy_value_training_fixture.jsonl` | 3 synthetic records | 4 | Software testing only |

## Candidate-evaluation stream

The 1,499-row table contains unique standard 24-residue peptides. Its `loss`
column is a positive reconstructed scalar reward and `fitness = -loss`. Across
all rows, the following expression reproduces `loss` to printed-score
precision:

```text
7.5/(1+mic_sa) + 7.5/(1+mic_ecoli)
+ 0.03*plddt + amp_probability
- 2.0*toxicity_score - 0.1*n_gram_kl_div
```

The legacy `amp_score` field stores the auxiliary MIC-support probability in a
one-element bracket representation. It is not a CAMP/PepNet/AMPlify consensus
score. The table omits MCTS visit policies, episode/step identifiers,
parent/action links, RNG states, predictor versions, and checkpoint linkage.
It is therefore an evaluated-candidate stream, not policy-training data or a
chronological optimization trajectory.

## Generated-sequence subset

The CSV and FASTA contain the same 203 sequences with matching `SGSP_0001` to
`SGSP_0203` identifiers and row order. The CSV contains two predicted MIC
endpoints, pLDDT, a legacy-reported hemolysis/toxicity field, n-gram KL, three
post-generation consensus outputs, and their retained weighted score.

The weighted consensus is not a calibrated probability: its three retained
coefficients sum to 1.05, and values can therefore exceed 1. Using the supplied
numeric columns, 20/203 rows meet the operational rule `pLDDT > 60`, both MIC
values `< 8`, and legacy hemolysis `< 1e-4`. The exact HemoDL version and weight
identity behind the legacy hemolysis field were not retained, so this is a
numeric audit of the table rather than an independently rerun predictor result.

All 203 selected rows pass the supplied `pLDDT > 60`, both-MIC `< 8`, and
legacy hemolysis `< 0.5` checks, while only 20 pass the much stricter legacy
hemolysis `< 1e-4` rule above. This selected subset is not the canonical
benchmark population behind the manuscript's Table 1 or Figure 9 and cannot
reproduce their reported rates. The 1,499-row candidate stream likewise is not
the chronological population behind Figure 3.

The sequence lengths do not match the 24-residue legacy checkpoint. The
repository does not claim that batch 920 generated this entire subset.

## N-gram reference

The JSON contains normalized 1-, 2-, and 3-gram reference distributions.
`sgsp_mcts.ngram.NgramKLDivergence` implements the maintained scoring
convention for this JSON and pins it by SHA-256 in each real-predictor run.
Source peptide IDs and
the original construction script were not retained; the file is a derived
study input rather than a rebuildable raw dataset. The retained candidate
table may reflect an earlier reference snapshot, so its stored KL values are
not represented as freshly recomputed from this JSON.

## Terms

See `DATA_MODEL_TERMS.md`. Review institutional disclosure and intellectual-
property requirements before mirroring unpublished designed sequences outside
the project repository.
