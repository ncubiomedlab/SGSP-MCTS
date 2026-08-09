# Reproducibility guide

## Three reproducibility levels

1. **Repository integrity**: source compiles, schemas load, limited data and
   hashes validate, and scope exclusions hold.
2. **Maintained workflow reproduction**: the synthetic collect-update path is
   runnable as shipped. A newly configured real run becomes repeatable only
   after users supply licensed predictor integrations, exact predictor and
   wrapper hashes, and an archived execution environment alongside the initial
   model, JSONL replay, run manifest, and checkpoints.
3. **Exact historical-run reproduction**: requires the original executed
   source commit, canonical replay, complete chronological trajectory,
   predictor weights and versions, exact value transform, final corrected
   checkpoint, optimizer/RNG state, and environment lock.

This release supports level 1 and level 2 for the bundled synthetic workflow.
It supplies the record contracts for a new real run but cannot reach level 2
for that run until users provide and archive the integrations described above.
It does not claim level 3 because the required historical assets were not all
retained.

## New scientific runs

- Prespecify sequence length, reward weights, missing-MIC policy, value center
  and scale, simulations, temperature, exploration noise, stopping rules,
  replay schedule, seeds, and number of collect-update cycles.
- Use one model per sequence length.
- Implement real predictors through a pinned wrapper and record all versions.
- Preserve every generated JSONL record, run manifest, initial state, periodic
  checkpoint, and final sequence table.
- Archive the exact git commit and an immutable environment or container.
- Run at least multiple independent seeds when comparing optimization methods.

## Training targets

The maintained default stores pre-action state $s_t$, MCTS visit policy
$\pi_t$, and a transformed post-mutation reward $r(s_{t+1})$. The target timing
matches the manuscript, but the tanh normalization and its parameters are
prospective reference choices because the historical transform was not
retained and the manuscript currently writes a raw reward target. The
transform is recorded because the scalar reward is unbounded while the value
head uses tanh. `episode_final_reward` remains available only
as an explicitly labeled alternative and cannot be mixed with post-action
targets within one run or training dataset.

## Integrity commands

```bash
python -m unittest discover -s tests -v
python scripts/validate_release.py
python scripts/build_manifest.py
```

After rebuilding the manifest, review the diff before committing it. A valid
manifest establishes byte integrity; it does not by itself establish exact
historical scientific reproduction.
