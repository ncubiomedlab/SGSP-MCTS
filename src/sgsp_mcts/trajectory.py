"""Canonical machine-readable artifact schemas."""

from __future__ import annotations

import csv
from pathlib import Path

TRAJECTORY_REQUIRED = (
    "run_id", "seed", "rng_state_before_search_sha256", "rng_state_sha256",
    "episode", "step", "event_type",
    "state_timing", "parent_sequence", "sequence",
    "action", "mutation_position", "from_residue", "to_residue",
    "root_visit_counts_json", "search_policy_json", "selected_action_probability",
    "amp_probability", "mic_Sa", "mic_Ec", "plddt", "hemolysis_score",
    "kl_divergence", "reward_mic", "reward_plddt", "reward_amp",
    "penalty_hemolysis", "penalty_kl", "total_reward", "loss",
    "value_prediction", "value_target", "target_definition", "policy_loss", "value_loss", "l2_loss",
    "termination_reason", "predictor_versions_json", "config_sha256",
    "model_state_sha256", "checkpoint_file_sha256",
)

GENERATED_REQUIRED = (
    "sequence_id", "method", "run_id", "sequence", "length", "seed",
    "start_sequence", "selected_for_synthesis", "shortlist_id", "amp_probability",
    "mic_Sa", "mic_Ec", "plddt", "hemolysis_score", "kl_divergence",
    "prefilter_pass", "benchmark_mic_pass", "benchmark_hemolysis_pass",
    "joint_pass", "blastp_top_hit", "blastp_identity",
    "nearest_known_levenshtein", "umap_x", "umap_y", "predictor_versions_json",
    "source_artifact", "config_sha256",
)


def validate_csv(path: str | Path, required: tuple[str, ...]) -> tuple[int, list[str]]:
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = [name for name in required if name not in fields]
        rows = sum(1 for _ in reader)
    return rows, missing


def validate_trajectory(path: str | Path) -> int:
    rows, missing = validate_csv(path, TRAJECTORY_REQUIRED)
    if missing:
        raise ValueError(f"trajectory missing columns: {', '.join(missing)}")
    if rows == 0:
        raise ValueError("trajectory has no rows")
    return rows


def validate_generated_sequences(path: str | Path) -> int:
    rows, missing = validate_csv(path, GENERATED_REQUIRED)
    if missing:
        raise ValueError(f"generated-sequence file missing columns: {', '.join(missing)}")
    if rows == 0:
        raise ValueError("generated-sequence file has no rows")
    return rows
