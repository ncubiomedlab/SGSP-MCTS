#!/usr/bin/env python3
"""Validate GitHub repository integrity without overclaiming historical reproduction."""

from __future__ import annotations

import csv
import hashlib
import json
from math import isfinite
from pathlib import Path
import re
import sys


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from sgsp_mcts.encoding import AMINO_ACIDS  # noqa: E402
from sgsp_mcts.training_data import load_training_jsonl  # noqa: E402


IGNORED_PARTS = {
    ".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache",
    "outputs", "build", "dist",
}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def ignored(path: Path, root: Path = PACKAGE_ROOT) -> bool:
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        parts = path.parts
    return (
        any(part in IGNORED_PARTS or part.endswith(".egg-info") for part in parts)
        or path.suffix.lower() in {".pyc", ".pyo"}
    )


def immutable_files(root: Path) -> dict[str, Path]:
    return {
        path.relative_to(root).as_posix(): path
        for path in root.rglob("*")
        if path.is_file() and not ignored(path, root) and path.name != "MANIFEST.sha256"
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    current_identifier: str | None = None
    current: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if current_identifier is not None:
                records.append((current_identifier, "".join(current)))
                current = []
            current_identifier = line[1:].strip()
        elif line.strip():
            current.append(line.strip())
    if current_identifier is not None:
        records.append((current_identifier, "".join(current)))
    return records


def numeric(row: dict[str, str], field: str, context: str) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{context}: invalid numeric field {field}") from exc
    if not isfinite(value):
        raise ValueError(f"{context}: non-finite numeric field {field}")
    return value


def valid_peptide(sequence: str, *, expected_length: int | None = None) -> bool:
    return bool(sequence) and (expected_length is None or len(sequence) == expected_length) and not (
        set(sequence) - set(AMINO_ACIDS)
    )


def validate_generated(root: Path, errors: list[str]) -> dict[str, int]:
    csv_path = root / "data/study_subset/generated_sequence_scores.csv"
    fasta_path = root / "data/study_subset/generated_sequences.fasta"
    if not csv_path.exists() or not fasta_path.exists():
        return {"generated_rows": 0, "strict_prefilter_rows": 0}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    fasta_records = read_fasta(fasta_path)
    fasta_ids = [identifier for identifier, _ in fasta_records]
    fasta_sequences = [sequence for _, sequence in fasta_records]
    sequences = [row.get("sequence", "") for row in rows]
    sequence_ids = [row.get("sequence_id", "") for row in rows]
    if len(rows) != 203 or len(set(sequences)) != 203:
        errors.append("generated sequence CSV must contain 203 unique sequences")
    if len(sequence_ids) != 203 or len(set(sequence_ids)) != 203 or any(not item for item in sequence_ids):
        errors.append("generated sequence CSV must contain 203 unique non-empty sequence IDs")
    if sequences != fasta_sequences:
        errors.append("generated sequence CSV and FASTA are not aligned in row order")
    if sequence_ids != fasta_ids:
        errors.append("generated sequence CSV and FASTA identifiers are not aligned")

    recomputed_flags: list[bool] = []
    numeric_fields = (
        "mic_sa", "mic_ecoli", "plddt", "legacy_reported_hemolysis_score",
        "n_gram_kl_div", "PepNet", "CAMP", "AMPlify", "weighted_consensus",
    )
    for index, row in enumerate(rows, start=1):
        context = f"generated row {index}"
        sequence = row.get("sequence", "")
        start_sequence = row.get("start_sequence", "")
        if not valid_peptide(sequence) or not valid_peptide(start_sequence):
            errors.append(f"{context}: non-standard or empty peptide sequence")
            continue
        if len(sequence) != len(start_sequence):
            errors.append(f"{context}: generated and start sequence lengths differ")
        try:
            values = {field: numeric(row, field, context) for field in numeric_fields}
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if not 0.0 <= values["plddt"] <= 100.0:
            errors.append(f"{context}: pLDDT outside [0,100]")
        if values["mic_sa"] < 0.0 or values["mic_ecoli"] < 0.0:
            errors.append(f"{context}: negative MIC")
        if not 0.0 <= values["legacy_reported_hemolysis_score"] <= 1.0:
            errors.append(f"{context}: legacy hemolysis score outside [0,1]")
        strict = (
            values["plddt"] > 60.0
            and values["mic_sa"] < 8.0
            and values["mic_ecoli"] < 8.0
            and values["legacy_reported_hemolysis_score"] < 1e-4
        )
        recorded_text = row.get("strict_prefilter_pass", "").lower()
        if recorded_text not in {"true", "false"}:
            errors.append(f"{context}: strict_prefilter_pass must be true or false")
        recorded = recorded_text == "true"
        if recorded != strict:
            errors.append(f"{context}: strict_prefilter_pass disagrees with numeric thresholds")
        recomputed_flags.append(strict)
    strict_count = sum(recomputed_flags)
    if strict_count != 20:
        errors.append(f"expected 20 recomputed strict-prefilter rows, observed {strict_count}")
    return {"generated_rows": len(rows), "strict_prefilter_rows": strict_count}


def validate_ngram(root: Path, errors: list[str]) -> dict[str, dict[str, float | int]]:
    path = root / "data/derived/high_activity_ngram_distribution.json"
    if not path.exists():
        return {"ngram_orders": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"invalid n-gram distribution JSON: {exc}")
        return {"ngram_orders": {}}
    if set(payload) != {"1", "2", "3"}:
        errors.append("n-gram distribution must contain exactly orders 1, 2, and 3")
    summary: dict[str, dict[str, float | int]] = {}
    expected_counts = {"1": 20, "2": 400, "3": 6614}
    for order, expected_count in expected_counts.items():
        entries = payload.get(order)
        if not isinstance(entries, dict):
            errors.append(f"n-gram order {order} must be an object")
            continue
        valid = True
        values: list[float] = []
        for gram, raw_value in entries.items():
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                valid = False
                continue
            values.append(value)
            if len(gram) != int(order) or set(gram) - set(AMINO_ACIDS) or not isfinite(value) or value < 0.0:
                valid = False
        total = sum(values)
        if len(entries) != expected_count or not valid or abs(total - 1.0) > 1e-12:
            errors.append(
                f"n-gram order {order} failed count/alphabet/finiteness/normalization checks"
            )
        summary[order] = {"entries": len(entries), "probability_sum": total}
    return {"ngram_orders": summary}


def validate_candidates(root: Path, errors: list[str]) -> dict[str, float | int | None]:
    path = root / "data/study_subset/representative_candidate_evaluations.csv"
    if not path.exists():
        return {"candidate_rows": 0, "candidate_reward_max_abs_error": None}
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    peptides = [row.get("peptide", "") for row in rows]
    if len(rows) != 1499 or len(set(peptides)) != 1499:
        errors.append("candidate-evaluation record must contain 1,499 unique peptides")

    maximum_error = 0.0
    for index, row in enumerate(rows, start=1):
        context = f"candidate row {index}"
        if not valid_peptide(row.get("peptide", ""), expected_length=24):
            errors.append(f"{context}: expected a 24-residue standard peptide")
            continue
        try:
            loss = numeric(row, "loss", context)
            fitness = numeric(row, "fitness", context)
            plddt = numeric(row, "plddt", context)
            mic_sa = numeric(row, "mic_sa", context)
            mic_ec = numeric(row, "mic_ecoli", context)
            toxicity = numeric(row, "toxicity_score", context)
            kl_divergence = numeric(row, "n_gram_kl_div", context)
            amp_text = row["amp_score"].strip()
            if not (amp_text.startswith("[") and amp_text.endswith("]")):
                raise ValueError(f"{context}: amp_score must retain its one-element bracket form")
            amp_probability = float(amp_text[1:-1])
            if not isfinite(amp_probability):
                raise ValueError(f"{context}: non-finite amp_score")
        except (KeyError, ValueError) as exc:
            errors.append(str(exc))
            continue
        if abs(fitness + loss) > 1e-9:
            errors.append(f"{context}: fitness no longer equals -loss")
        if not 0.0 <= plddt <= 100.0 or mic_sa < 0.0 or mic_ec < 0.0:
            errors.append(f"{context}: invalid pLDDT or MIC range")
        if not 0.0 <= toxicity <= 1.0 or not 0.0 <= amp_probability <= 1.0 or kl_divergence < 0.0:
            errors.append(f"{context}: invalid toxicity, AMP probability, or KL range")
        reconstructed = (
            7.5 / (1.0 + mic_sa)
            + 7.5 / (1.0 + mic_ec)
            + 0.03 * plddt
            + amp_probability
            - 2.0 * toxicity
            - 0.1 * kl_divergence
        )
        maximum_error = max(maximum_error, abs(reconstructed - loss))
    if maximum_error > 5e-8:
        errors.append(
            "candidate loss does not match the recovered MIC-inclusive reward formula "
            f"(max absolute error {maximum_error:.3g})"
        )
    return {
        "candidate_rows": len(rows),
        "candidate_reward_max_abs_error": maximum_error,
    }


def corrected_run_is_verifiable(root: Path, warnings: list[str]) -> bool:
    checkpoint = root / "models/policy_value_corrected/final_checkpoint.pt"
    training_data = root / "data/canonical/training_examples.jsonl"
    run_manifest = root / "data/canonical/run_manifest.json"
    if not all(path.is_file() for path in (checkpoint, training_data, run_manifest)):
        warnings.append(
            "prospective corrected-run artifacts are not verifiable: a corrected final "
            "checkpoint, canonical self-play JSONL, and canonical run manifest are not all supplied"
        )
        return False
    try:
        examples = load_training_jsonl(training_data)
        manifest = json.loads(run_manifest.read_text(encoding="utf-8"))
        if len(examples) < 2:
            raise ValueError("canonical training data must contain at least two records")
        if checkpoint.stat().st_size < 1024:
            raise ValueError("corrected final checkpoint is unexpectedly small")
        if manifest.get("training_data_sha256") != sha256(training_data):
            raise ValueError("canonical training-data checksum does not match run manifest")
        if manifest.get("checkpoint_sha256") != sha256(checkpoint):
            raise ValueError("canonical checkpoint checksum does not match run manifest")
        source_identity = manifest.get("source_commit") or manifest.get(
            "source_tree_manifest_sha256"
        )
        if not source_identity or not manifest.get("predictor_versions"):
            raise ValueError(
                "canonical run manifest lacks a source identity or predictor versions"
            )
        if (
            "source_tree_manifest_sha256" in manifest
            and not SHA256_RE.fullmatch(str(manifest["source_tree_manifest_sha256"]))
        ):
            raise ValueError("canonical source-tree manifest hash is invalid")
    except Exception as exc:
        warnings.append(f"canonical corrected-run assets failed validation: {exc}")
        return False
    return True


def main() -> int:
    root = PACKAGE_ROOT
    errors: list[str] = []
    warnings: list[str] = []
    required = [
        "README.md",
        "LICENSE",
        "DATA_MODEL_TERMS.md",
        "CITATION.cff",
        "SECURITY.md",
        ".github/workflows/ci.yml",
        "src/sgsp_mcts/network.py",
        "src/sgsp_mcts/ngram.py",
        "src/sgsp_mcts/trainer.py",
        "src/sgsp_mcts/self_play.py",
        "src/sgsp_mcts/training_data.py",
        "scripts/train_policy_value.py",
        "scripts/collect_self_play.py",
        "scripts/run_training_loop.py",
        "models/policy_value_legacy/policy_value_net_batch_920.pth",
        "data/study_subset/representative_candidate_evaluations.csv",
        "data/study_subset/generated_sequences.fasta",
        "data/study_subset/generated_sequence_scores.csv",
        "data/derived/high_activity_ngram_distribution.json",
        "models/policy_value_legacy/MODEL_CARD.md",
        "MANIFEST.sha256",
    ]
    for relative in required:
        if not (root / relative).is_file():
            errors.append(f"missing required file: {relative}")

    forbidden_parts = {
        "md_legacy_unverified", "md_simulation", "molecular_dynamics",
        "docking", "hdock", "gromacs", "baseline", "baselines",
        "draw_figure", "figure", "figures", "legacy_source",
        "mic_support_classifier_legacy",
    }
    forbidden = [
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if not ignored(path, root)
        and any(part.lower().replace(" ", "_") in forbidden_parts for part in path.relative_to(root).parts)
    ]
    if forbidden:
        errors.append("out-of-scope structural/baseline/figure assets found: " + ", ".join(forbidden[:10]))

    for path in list((root / "src").rglob("*.py")) + list((root / "scripts").glob("*.py")):
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except SyntaxError as exc:
            errors.append(f"Python compile failure in {path.relative_to(root)}: {exc}")

    try:
        fixture = load_training_jsonl(
            root / "data/examples/policy_value_training_fixture.jsonl", expected_length=4
        )
        if len(fixture) != 3:
            errors.append("synthetic training fixture must contain exactly 3 records")
    except Exception as exc:
        errors.append(f"training fixture validation failed: {exc}")

    data_summary = {
        **validate_generated(root, errors),
        **validate_candidates(root, errors),
        **validate_ngram(root, errors),
    }

    legacy_checkpoint = root / "models/policy_value_legacy/policy_value_net_batch_920.pth"
    checkpoint_hash = sha256(legacy_checkpoint) if legacy_checkpoint.exists() else None
    if checkpoint_hash and checkpoint_hash != "8db1b051deccd85ad219500841e732b0090a5b5b68f52730fd0f6e4fa548df6c":
        errors.append("legacy batch-920 checkpoint checksum changed")

    corrected_run_artifacts_verifiable = corrected_run_is_verifiable(root, warnings)
    warnings.append(
        "exact historical-run reproduction is not claimed because the original replay, "
        "executed source revision, predictor environment, and corrected final model were not retained"
    )
    warnings.append("the 1,499-row file is an evaluated-candidate stream, not chronological MCTS training data")

    manifest_path = root / "MANIFEST.sha256"
    if manifest_path.exists():
        manifest_entries: dict[str, str] = {}
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            try:
                expected, relative = line.split("  ", 1)
            except ValueError:
                errors.append(f"malformed manifest line: {line!r}")
                continue
            if not SHA256_RE.fullmatch(expected):
                errors.append(f"invalid manifest hash for {relative}")
            manifest_entries[relative] = expected
        actual_files = immutable_files(root)
        missing_from_manifest = sorted(set(actual_files) - set(manifest_entries))
        extra_in_manifest = sorted(set(manifest_entries) - set(actual_files))
        if missing_from_manifest:
            errors.append("files missing from manifest: " + ", ".join(missing_from_manifest))
        if extra_in_manifest:
            errors.append("manifest lists absent files: " + ", ".join(extra_in_manifest))
        for relative, path in actual_files.items():
            expected = manifest_entries.get(relative)
            if expected and sha256(path) != expected:
                errors.append(f"manifest checksum mismatch: {relative}")

    public_documents = [
        root / "README.md",
        root / "CITATION.cff",
        *sorted((root / "docs").glob("*.md")),
    ]
    public_text = "\n".join(
        path.read_text(encoding="utf-8") for path in public_documents if path.is_file()
    )
    placeholder_tokens = ("PUBLIC REPOSITORY URL", "ARCHIVAL DOI", "[XX]", "example.org")
    has_placeholders = any(token in public_text for token in placeholder_tokens)
    if has_placeholders:
        errors.append("public documentation contains unresolved placeholder text")

    license_path = root / "LICENSE"
    license_text = license_path.read_text(encoding="utf-8") if license_path.is_file() else ""
    code_license_valid = "MIT License" in license_text and len(license_text) > 500
    if not code_license_valid:
        errors.append("LICENSE is missing or is not a complete MIT license text")
    terms_path = root / "DATA_MODEL_TERMS.md"
    terms_text = terms_path.read_text(encoding="utf-8") if terms_path.is_file() else ""
    artifact_terms_valid = (
        len(terms_text) > 300
        and "generated_sequence_scores.csv" in terms_text
        and "policy_value_net_batch_920.pth" in terms_text
    )
    if not artifact_terms_valid:
        errors.append("DATA_MODEL_TERMS.md does not enumerate the bundled study artifacts")

    repository_valid = not errors
    technical_structure_ready = (
        repository_valid and code_license_valid and artifact_terms_valid and not has_placeholders
    )
    warnings.append(
        "public release still requires named-author metadata plus coauthor and "
        "institutional rights approval; automated checks cannot grant either"
    )
    result = {
        "automated_integrity_checks_pass": repository_valid,
        "technical_github_structure_ready": technical_structure_ready,
        "corrected_run_artifacts_verifiable": corrected_run_artifacts_verifiable,
        "public_release_approval_required": True,
        "scope_exclusions_verified": not forbidden,
        "legacy_checkpoint_sha256": checkpoint_hash,
        "data_summary": data_summary,
        "errors": errors,
        "warnings": warnings,
    }
    print(json.dumps(result, indent=2))
    return 0 if repository_valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
