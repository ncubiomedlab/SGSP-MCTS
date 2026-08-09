# SGSP-MCTS

Reference code and limited study artifacts for **Surrogate-Guided Self-Play
Monte Carlo Tree Search for Antimicrobial Peptide Sequence Optimization and
*In Vitro* Antibacterial Assessment**.

SGSP-MCTS treats peptide optimization as a single-player sequential decision
problem. A policy-value network guides Monte Carlo tree search over single-site
amino-acid substitutions, while a composite surrogate reward balances
predicted MIC, MIC-support probability, ESMFold pLDDT, predicted hemolysis,
and divergence from high-activity AMP n-gram statistics.

This repository is intentionally limited to model training and peptide
sequence search. It contains no docking or molecular-dynamics code or data.

## Release status

| Capability | Status |
|---|---|
| Install, test, and validate the repository | Included |
| Run synthetic self-play and policy-value training | Included |
| Run iterative collect-update cycles with high-score restarts | Included |
| JSON interface for user-supplied real surrogate predictors | Interface and template included; predictors are not bundled |
| Compute the bundled 1-3-gram KL term | Included |
| Inspect the retained batch-920 policy-value checkpoint | Included, legacy |
| Recreate the exact historical training run | Not claimed |

The exact historical replay buffer, complete chronological trajectory,
corrected final checkpoint, executed source revision, and full predictor
environment were not retained. The repository therefore separates maintained
code from retained study artifacts and does not present the latter as outputs
of a corrected rerun.

Before making the repository public, complete the
[publishing checklist](docs/PUBLISHING_CHECKLIST.md), including named-author
metadata and coauthor/institutional approval for every bundled study artifact.

## Repository layout

| Path | Contents |
|---|---|
| `src/sgsp_mcts/` | Maintained state/action encoding, mutation environment, single-player PUCT, reward, n-gram KL, policy-value network, self-play records, and trainer |
| `scripts/run_training_loop.py` | Iterative self-play, replay, model update, checkpoint, manifest, and high-score restart driver |
| `scripts/collect_self_play.py` | One-shot self-play collection |
| `scripts/train_policy_value.py` | Training and trusted-checkpoint resume |
| `configs/` | Synthetic smoke configurations and 24-residue scientific-run templates |
| `data/examples/` | Three synthetic training records used only by tests |
| `data/study_subset/` | Limited candidate and generated-sequence tables |
| `data/derived/` | Retained high-activity n-gram reference distribution |
| `models/policy_value_legacy/` | Retained batch-920 checkpoint and model card |
| `schemas/` | Policy-value JSONL and prospective trajectory schemas |
| `tests/` | Core, schema, training, self-play, and integrity tests |
| `docs/` | Detailed data, model, predictor, scope, and reproducibility notes |

## Installation

Python 3.10-3.12 is supported.

```bash
cd SGSP-MCTS
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[training,test]"
```

The training extra requires PyTorch 2.10 or later. This project targets a
GitHub source checkout: wheels contain the Python library, while the commands,
configurations, limited artifacts, and validation workflow below use the full
repository tree.

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Run the validation suite:

```bash
python -m unittest discover -s tests -v
python scripts/validate_release.py
```

The second command validates the limited data, model hash, scope exclusions,
public repository files, and `MANIFEST.sha256`. Automated integrity is reported
separately from the presence of prospective corrected-run artifacts; neither
result substitutes for scientific or publication-rights review.

## Quick start: complete synthetic training loop

The following command exercises the entire maintained collect-update-restart
path using deterministic synthetic scores. Its outputs are software tests, not
scientific AMP predictions.

```bash
python scripts/run_training_loop.py \
  --start-sequence RRRR \
  --self-play-config configs/self_play_smoke.json \
  --reward-config configs/reward_smoke.json \
  --trainer-config configs/trainer_smoke.json \
  --output-dir outputs/smoke_loop \
  --run-id synthetic-smoke \
  --iterations 2 \
  --synthetic-smoke
```

The driver writes:

- a randomly initialized model `state_dict`;
- per-iteration policy-value checkpoints;
- versioned, validated replay JSONL files;
- a run manifest containing source-tree, configuration, declared predictor,
  model-state, replay-file, wrapper-file, and checkpoint-file hashes;
- the high-scoring sequences selected to seed the next iteration.

Each model instance is length-specific because the manuscript architecture
uses dense policy and value heads whose dimensions depend on peptide length.
Run separate training jobs for different sequence lengths.

## Separate collection and training commands

Collect targets using the manuscript's post-mutation timing and the maintained
implementation's explicitly recorded value transform:

```bash
python scripts/collect_self_play.py \
  --start-sequence RRRR \
  --self-play-config configs/self_play_smoke.json \
  --reward-config configs/reward_smoke.json \
  --output outputs/self_play.jsonl \
  --run-id synthetic-smoke \
  --synthetic-smoke
```

Train the policy-value network:

```bash
python scripts/train_policy_value.py \
  --data outputs/self_play.jsonl \
  --config configs/trainer_smoke.json \
  --checkpoint outputs/policy_value.pt \
  --metrics outputs/training_metrics.json \
  --run-id synthetic-smoke
```

Full trainer checkpoints contain optimizer and RNG state and use pickle
deserialization. Resume only a checkpoint you trust:

```bash
python scripts/train_policy_value.py \
  --data outputs/self_play.jsonl \
  --config configs/trainer_smoke.json \
  --checkpoint outputs/policy_value_resumed.pt \
  --metrics outputs/training_metrics_resumed.json \
  --run-id synthetic-smoke \
  --resume outputs/policy_value.pt \
  --trust-checkpoint
```

## Real surrogate integration

The repository does not redistribute AMPActiPred, HemoDL, ESMFold, ESM-2, or
the auxiliary MIC-support model. Copy
`examples/predictor_wrapper_template.py` to `predictor_wrapper.py`, implement
it with locally installed and licensed predictors, and record exact source and
weight identifiers. Only then supply the implemented command as a JSON array:

```bash
python scripts/run_training_loop.py \
  --start-sequence FLPMLAGLAANFLPKIVCKITKKC \
  --self-play-config configs/self_play_24aa_template.json \
  --reward-config configs/reward_24aa_template.json \
  --trainer-config configs/trainer_24aa_template.json \
  --output-dir outputs/scientific_run \
  --run-id sgsp-run-001 \
  --iterations 5 \
  --evaluator-command-json '["python","predictor_wrapper.py"]'
```

The evaluator receives one line on standard input:

```json
{"sequence": "PEPTIDE"}
```

It must return:

```json
{
  "sequence": "PEPTIDE",
  "mic": {"Sa": 4.0, "Ec": 6.0},
  "mic_unit": "ug/mL",
  "plddt": 72.5,
  "amp_probability": 0.91,
  "hemolysis_score": 0.00002,
  "predictor_versions": {
    "AMPActiPred": "source-commit-and-weight-sha256",
    "HemoDL": "source-commit-and-weight-sha256",
    "ESMFold": "package-version-and-model-sha256",
    "MIC-support": "model-sha256"
  }
}
```

`Sa` means *Staphylococcus aureus* and `Ec` means *Escherichia coli*.
Every `mic` value must be a raw predicted MIC in `ug/mL`, not a micromolar,
log-transformed, normalized, or classification score. `plddt` is on the
0–100 scale. `amp_probability` and `hemolysis_score` are probabilities in
`[0,1]`: higher means more AMP-like and more hemolytic, respectively.
`amp_probability` is the manuscript's auxiliary MIC-support probability $A$;
it is not CAMP/PepNet/AMPlify consensus and is not an AMPActiPred MIC value.
The prospective template fails closed if either weighted endpoint is absent.
For a prespecified analysis that permits undefined endpoints, omit that key
from `mic` and explicitly set `missing_mic_policy: "omit"`; the unavailable
MIC component then contributes zero while $A$ continues to guide the search.

The maintained command evaluator computes KL divergence itself from
`data/derived/high_activity_ngram_distribution.json`, records that file's
SHA-256 as predictor provenance, and ignores any externally returned KL field.
Predictor identifiers must be nonempty and stable throughout a run. The driver
records the command hash and hashes any command arguments that are local files;
the exact executable environment must still be archived separately. Never put
API keys or passwords in command arguments—use environment variables or a
secret manager so credentials are not written to provenance files.

## Method contract

### State, action, and stopping

- State $s_t$: a `20 x L` one-hot peptide matrix.
- Action $a = 20i + j$: substitute position $i$ with amino acid $j$.
- The exact channel/action alphabet is `ARNDCQEGHILKMFPSTWYV`.
- Legal search actions exclude no-change and already visited sequences.
- Direct invalid, no-change, or reversion attempts produce explicit terminal
  transitions.
- An accepted decrease terminates the episode when `stop_on_decrease` is
  enabled; ten consecutive non-improving steps are the manuscript default.

Action index `0` is handled correctly as an integer action; it is legal only
when replacing the residue at position 0 with `A` actually changes the
sequence.

The no-revisit history is local to one episode. A high-score restart begins a
new episode with a fresh history.

### Reward and value target

For available MIC endpoints, the scalar reward is:

$$
R(s)=\sum_b \frac{w_b}{1+\mathrm{MIC}_b(s)}
+ w_{pLDDT}\,pLDDT(s)
+ w_{AMP}\,A(s)
- w_{Hemo}\,H(s)
- w_{KL}\,D(s).
$$

The endpoint sum is the maintained implementation's named-endpoint
generalization of the manuscript's MIC term. The default training tuple uses
the manuscript's post-mutation timing:

$$
(s_t,\pi_t,z_t), \qquad
z_t=\tanh\!\left(\frac{R(s_{t+1})-c}{k}\right).
$$

The explicit transform maps the unbounded scalar reward to the value head's
`[-1,1]` range. This tanh target normalization, its center and scale,
Dirichlet-noise settings, learning rate, and optimization schedule are
prospective reference choices; they were not recovered as exact historical
settings and the manuscript must define them if this implementation is used
for a new reported run. Every row stores the raw reward, transform parameters,
pre-search and pre-action RNG states and hashes, surrogate values, predictor
versions, configuration hash, and model-state hash. The optional
`episode_final` target mode is retained as an explicitly labeled experimental
variant; it is not the default reference mapping.

### Policy-value network

- shared 1D-CNN trunk: 32, 64, and 128 filters;
- policy head: 80- and 20-filter convolutions plus an `L x 20` dense output;
- value head: 128-unit dense layer plus a single tanh output;
- objective: value MSE, MCTS-policy cross-entropy, and explicit L2 penalty.

## Bundled study artifacts

| Artifact | Size/content | Compatibility and claim boundary |
|---|---|---|
| `policy_value_net_batch_920.pth` | Legacy state dictionary, `L=24` | Inspect with `legacy_network.py`; not compatible with the maintained network and not called a corrected final model |
| `representative_candidate_evaluations.csv` | 1,499 unique 24-residue candidates | Candidate-evaluation stream; lacks visit policies and cannot train the policy head |
| `generated_sequence_scores.csv` and FASTA | 203 unique peptides: 201 of length 23 and 2 of length 37 | Available generated subset; not attributable to the 24-residue checkpoint |
| `high_activity_ngram_distribution.json` | Normalized 1-, 2-, and 3-gram tables | Retained derived reference; source peptide identifiers were not retained |
| `policy_value_training_fixture.jsonl` | 3 synthetic records, `L=4` | Software testing only |

Using the numeric columns supplied in the 203-row table, 20 rows satisfy the
operational joint rule `pLDDT > 60`, both predicted MIC values `< 8`, and the
legacy-reported hemolysis field `< 1e-4`. Because the exact provenance of that
legacy hemolysis field was not fully retained, this count is not presented as
an independently re-executed HemoDL result.
This subset is not the canonical cohort behind the manuscript's benchmark
rates, Figure 9, or Table 1 and cannot reproduce those results. Likewise, the
1,499-row candidate stream is not Figure 3 chronology.

See [data documentation](docs/DATA.md), [model card](models/policy_value_legacy/MODEL_CARD.md),
and [reproducibility notes](docs/REPRODUCIBILITY.md) for details.

## Verify the retained checkpoint

The batch-920 SHA-256 is:

```text
8db1b051deccd85ad219500841e732b0090a5b5b68f52730fd0f6e4fa548df6c
```

After installing PyTorch:

```bash
python scripts/inspect_legacy_checkpoint.py
```

The loader uses `weights_only=True`. Do not disable this protection for an
untrusted checkpoint.

## Citation

Citation metadata are provided in `CITATION.cff`. After the associated article
is published, cite both the article and the exact tagged software release used
for analysis.

## License and external resources

Original source code is released under the MIT License. Bundled study data and
the retained model artifact are governed by `DATA_MODEL_TERMS.md`. External
predictors and databases retain their own licenses; see
`THIRD_PARTY_NOTICES.md` and `docs/THIRD_PARTY_MODELS.md`.

Before publication, replace the collective author metadata with the final
author and copyright-holder details, add the repository URL/DOI when known,
and complete the approval steps in `docs/PUBLISHING_CHECKLIST.md`.
