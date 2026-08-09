# Models and checkpoint formats

## Maintained policy-value network

`sgsp_mcts.network.PolicyValueNetwork` implements the manuscript architecture
for one fixed sequence length. Corrected trainer checkpoints contain model and
optimizer state, Python/NumPy/PyTorch/CUDA RNG states, trainer configuration,
run identity, data hashes, value-transform metadata, and training history.

Full corrected trainer checkpoints require pickle deserialization. The API and
CLIs therefore refuse to load them without an explicit trust decision. Never
set `trust_checkpoint=True` or use `--trust-checkpoint` for a file from an
untrusted source.

No corrected scientific final checkpoint or canonical replay buffer was
retained in the supplied materials.

## Retained batch-920 checkpoint

The bundled legacy file is described in
`models/policy_value_legacy/MODEL_CARD.md`. It is a length-24 state dictionary,
not a corrected final checkpoint. Its compatible loader uses
`weights_only=True` and verifies tensor shapes through strict state-dictionary
loading.

## External surrogate models

AMPActiPred, HemoDL, ESMFold, and ESM-2 are not bundled. The auxiliary
MIC-support weight arrays from the research working directory are also not
redistributed because a complete framework lock, training provenance, model
card, and redistribution authorization were not available. A scientific run
must expose all real predictors through the JSON contract, record exact source
commits and weight checksums, and preserve those identifiers in every record
and run manifest.
