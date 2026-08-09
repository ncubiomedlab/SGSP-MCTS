# Retained policy-value checkpoint: batch 920

## Summary

`policy_value_net_batch_920.pth` is the latest retained policy-value state
dictionary found in the study working materials. It is included to satisfy
model-transparency and provenance needs. It is a legacy study artifact, not a
corrected final model and not the output of the maintained trainer in
`src/sgsp_mcts/trainer.py`.

| Field | Value |
|---|---|
| Sequence length | 24 residues |
| State tensor | `20 x 24` one-hot encoding |
| Channel/action alphabet | `ARNDCQEGHILKMFPSTWYV` |
| Output actions | 480 flattened substitutions |
| Format | PyTorch state dictionary |
| SHA-256 | `8db1b051deccd85ad219500841e732b0090a5b5b68f52730fd0f6e4fa548df6c` |
| Compatible loader | `sgsp_mcts.legacy_network.LegacyPolicyValueNetwork` |

## Architecture compatibility

The checkpoint uses the recovered legacy architecture: a 32/64/128-filter
convolutional trunk, an 80-filter policy convolution followed by a
length-specific dense projection, and a pooled 20-filter value path followed
by 128- and 1-unit dense layers. It must not be loaded into the maintained
manuscript-described `PolicyValueNetwork`, whose policy head contains an
additional 20-filter convolution and whose value head flattens the shared
trunk.

## Known limitation

The final action-projection weight and bias were unchanged between retained
batch-10 and batch-920 files, although the other tensors changed. This is
recorded in `frozen_action_projection_audit.json`. The artifact therefore
must not be described as evidence that every policy-head parameter was
successfully optimized.

The checkpoint lacks optimizer state, source commit, exact predictor versions,
canonical replay data, and a complete run manifest. It cannot by itself
reconstruct the reported historical training run or the 203-sequence subset,
which contains peptides of different lengths.

## Safe loading

Verify the SHA-256 above, install PyTorch 2.10 or later, and run:

```bash
python scripts/inspect_legacy_checkpoint.py
```

The compatible loader uses `torch.load(..., weights_only=True)`. Do not replace
this with unrestricted pickle loading for files obtained from untrusted
sources.
