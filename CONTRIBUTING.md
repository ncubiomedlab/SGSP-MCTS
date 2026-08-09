# Contributing

Contributions that improve correctness, portability, documentation, tests, or
predictor interoperability are welcome.

1. Create a focused branch and keep scientific and formatting changes
   separate where practical.
2. Add or update tests for every behavioral change.
3. Run `python -m unittest discover -s tests -v` and
   `python scripts/validate_release.py`.
4. Rebuild `MANIFEST.sha256` with `python scripts/build_manifest.py`.
5. Explain any change to reward semantics, target construction, stopping
   rules, predictor versions, or data provenance in the pull request.

Do not add third-party model weights, database exports, clinical data, or
unpublished peptide collections without documented redistribution authority.
Do not submit untrusted PyTorch checkpoint files.
