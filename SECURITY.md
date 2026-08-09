# Security policy

## Supported version

Security fixes are applied to the current `main` branch and the latest tagged
release.

## Checkpoint safety

PyTorch trainer checkpoints contain optimizer and random-number-generator
state and therefore require pickle deserialization. Never load a checkpoint
from an untrusted source. The command-line tools require an explicit
`--trust-checkpoint` flag before deserializing a full trainer checkpoint.

The bundled batch-920 legacy artifact is loaded with
`torch.load(..., weights_only=True)` and is pinned by SHA-256 in its model
card and `MANIFEST.sha256`. This repository requires PyTorch 2.10 or later,
which includes the security fix needed for this restricted-loading path.
Verify the hash before loading it. Do not weaken the version constraint or
the restricted loader for an untrusted artifact.

See the upstream PyTorch advisory for the affected and patched versions:
<https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p>.

## Predictor command safety

The collection drivers record command and local wrapper hashes for provenance.
Never place API tokens, passwords, or private key paths in command arguments.
Pass credentials through environment variables or a dedicated secret store,
and keep secrets out of predictor manifests, logs, issues, and pull requests.

## Reporting a vulnerability

Please use GitHub's private security-advisory feature for the repository. Do
not include unpublished peptide sequences, credentials, patient information,
or other sensitive research data in a public issue.
