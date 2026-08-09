# External predictor integration

SGSP-MCTS consumes four scientific signals from external or auxiliary models:

| Output field | Scientific role |
|---|---|
| `mic` | AMPActiPred-oriented MIC estimates by named bacterial endpoint |
| `amp_probability` | Auxiliary MIC-support probability $A$ |
| `plddt` | ESMFold structural-confidence estimate |
| `hemolysis_score` | HemoDL hemolysis estimate |

The repository computes the n-gram KL term locally from the retained JSON.
The JSON contract requires raw predicted MIC values in `ug/mL`; it rejects
micromolar, log-transformed, normalized, and classification outputs. pLDDT is
0–100, while AMP and hemolysis probabilities are in `[0,1]` with larger values
meaning more AMP-like and more hemolytic, respectively.

Before a scientific run:

1. obtain each predictor from its official provider;
2. verify license and model-redistribution terms;
3. pin the source commit, package version, model weight SHA-256, inference
   options, and hardware/software environment;
4. implement the JSON stdin/stdout wrapper shown in the root README;
5. retain predictor identifiers in every output row and the run manifest;
6. document how unavailable MIC endpoints are represented and whether the run
   uses `missing_mic_policy: "omit"` or `"error"`.

The external command must output raw predictor results. It must not silently
apply screening thresholds, substitute a sentinel MIC, or relabel consensus
scores as the MIC-support probability.

Provider links:

- AMPActiPred: <https://github.com/lantianyao/AMPActiPred>
- HemoDL: <https://github.com/abcair/HemoDL>
- ESMFold and ESM-2: <https://github.com/facebookresearch/esm>

Public repository visibility alone does not grant permission to reuse code or
weights. Obtain explicit terms from the provider when a recognized license or
model-use grant is absent, and pin the exact provider revision used by the
run. These external projects are linked only; none of their code or weights is
included here.
