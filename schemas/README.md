# Schema boundary

- `training_examples.schema.json` is the machine-readable schema consumed by
  the maintained policy--value trainer. Schema 1.2 requires an explicit
  `target_definition`: `post_action_reward` follows the manuscript's target
  timing, while `episode_final_reward` is an optional labeled variant. The
  tanh normalization is a prospective implementation choice, not a recovered
  historical setting.
- `corrected_run_trajectory_schema.csv` and
  `corrected_run_generated_sequences_schema.csv` define the richer records
  required for a future corrected scientific run. They do not describe the
  retained 1,499-row candidate table or the compact 203-sequence score table.
- The two retained study-subset files preserve their own header-level schema.
  Their limitations and column meanings are documented in `data/README.md`.

This distinction prevents prospective corrected-run fields from being
misread as fields recovered from the legacy working directory.
