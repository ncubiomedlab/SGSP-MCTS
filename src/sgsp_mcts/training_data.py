"""Strict policy--value training-record schema for SGSP-MCTS.

The retained candidate-evaluation table is not training data because it does
not contain MCTS visit policies.  This module defines the compact JSONL format
expected by the corrected trainer and fails on incomplete or ambiguous rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .encoding import AMINO_ACIDS, apply_action, one_hot, validate_sequence


TRAINING_SCHEMA_VERSION = "1.2"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
TARGET_DEFINITIONS = {"post_action_reward", "episode_final_reward"}


@dataclass(frozen=True)
class TrainingExample:
    sequence: str
    target_policy: tuple[float, ...]
    target_value: float
    target_definition: str
    run_id: str
    episode: int
    step: int
    seed: int
    rng_state_sha256: str
    value_transform: Mapping[str, Any]
    raw_reward: float
    config_sha256: str
    model_state_sha256: str
    surrogate_scores: Mapping[str, Any]
    predictor_versions: Mapping[str, str]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def sequence_length(self) -> int:
        return len(self.sequence)

    @property
    def action_space_size(self) -> int:
        return len(self.target_policy)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_sha256(value: Any, field_name: str) -> str:
    normalized = str(value).strip()
    if not SHA256_PATTERN.fullmatch(normalized):
        raise ValueError(f"{field_name} must be exactly 64 hexadecimal SHA-256 characters")
    return normalized


def _dense_policy(payload: Sequence[float] | Mapping[str, float], size: int) -> tuple[float, ...]:
    if isinstance(payload, Mapping):
        dense = np.zeros(size, dtype=np.float64)
        for raw_action, raw_probability in payload.items():
            try:
                action = int(raw_action)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid policy action {raw_action!r}") from exc
            if action < 0 or action >= size:
                raise ValueError(f"policy action {action} outside [0,{size})")
            if dense[action] != 0.0:
                raise ValueError(f"duplicate policy action {action}")
            dense[action] = float(raw_probability)
    else:
        dense = np.asarray(list(payload), dtype=np.float64)
        if dense.shape != (size,):
            raise ValueError(f"target_policy must contain exactly {size} probabilities")

    if not np.all(np.isfinite(dense)) or np.any(dense < 0.0):
        raise ValueError("target_policy probabilities must be finite and non-negative")
    total = float(dense.sum())
    if not np.isclose(total, 1.0, rtol=0.0, atol=1e-6):
        raise ValueError(f"target_policy must sum to 1 (observed {total:.12g})")
    return tuple(float(value) for value in dense)


def example_from_mapping(payload: Mapping[str, Any], *, expected_length: int | None = None) -> TrainingExample:
    required = {
        "schema_version", "run_id", "episode", "step", "seed", "rng_state_sha256",
        "sequence", "target_policy", "target_value", "target_definition",
        "value_transform", "raw_reward",
        "config_sha256", "model_state_sha256", "surrogate_scores", "predictor_versions",
    }
    allowed = required | {"metadata"}
    missing = sorted(required - set(payload))
    unknown = sorted(set(payload) - allowed)
    if missing:
        raise ValueError("missing required fields: " + ", ".join(missing))
    if unknown:
        raise ValueError("unknown training fields: " + ", ".join(unknown))
    if str(payload["schema_version"]) != TRAINING_SCHEMA_VERSION:
        raise ValueError("unsupported training schema version")
    sequence = validate_sequence(str(payload["sequence"]))
    if expected_length is not None and len(sequence) != expected_length:
        raise ValueError(f"expected sequence length {expected_length}, observed {len(sequence)}")
    action_space_size = len(sequence) * len(AMINO_ACIDS)
    target_policy = _dense_policy(payload["target_policy"], action_space_size)
    for position, residue in enumerate(sequence):
        retain_action = position * len(AMINO_ACIDS) + AMINO_ACIDS.index(residue)
        if target_policy[retain_action] != 0.0:
            raise ValueError(
                f"target_policy assigns probability to a no-op action at position {position}"
            )
    target_value = float(payload["target_value"])
    if not isfinite(target_value) or not -1.0 <= target_value <= 1.0:
        raise ValueError("target_value must be finite and inside [-1,1]")
    target_definition = str(payload["target_definition"])
    if target_definition not in TARGET_DEFINITIONS:
        raise ValueError(
            "target_definition must be 'post_action_reward' or 'episode_final_reward'"
        )
    raw_reward = float(payload["raw_reward"])
    if not isfinite(raw_reward):
        raise ValueError("raw_reward must be finite")

    for name in ("episode", "step", "seed"):
        if isinstance(payload[name], bool) or not isinstance(payload[name], int):
            raise ValueError(f"{name} must be an integer")
    episode = payload["episode"]
    step = payload["step"]
    seed = payload["seed"]
    if episode < 0 or step < 0 or seed < 0:
        raise ValueError("episode, step, and seed must be non-negative integers")
    run_id = str(payload["run_id"]).strip()
    if not run_id:
        raise ValueError("run_id must not be empty")
    rng_state_sha256 = require_sha256(payload["rng_state_sha256"], "rng_state_sha256")
    from .value_transform import ValueTransform

    value_transform = ValueTransform.from_mapping(dict(payload["value_transform"])).to_mapping()
    transformed_reward = ValueTransform.from_mapping(value_transform).forward(raw_reward)
    if not np.isclose(target_value, transformed_reward, rtol=0.0, atol=1e-9):
        raise ValueError("target_value does not match value_transform(raw_reward)")
    config_sha256 = require_sha256(payload["config_sha256"], "config_sha256")
    model_state_sha256 = require_sha256(
        payload["model_state_sha256"], "model_state_sha256"
    )
    if not isinstance(payload["surrogate_scores"], Mapping) or not payload["surrogate_scores"]:
        raise ValueError("surrogate_scores must be a non-empty object")
    if not isinstance(payload["predictor_versions"], Mapping) or not payload["predictor_versions"]:
        raise ValueError("predictor_versions must be a non-empty object")
    predictor_versions = {
        str(key).strip(): str(value).strip()
        for key, value in payload["predictor_versions"].items()
    }
    if any(not key or not value for key, value in predictor_versions.items()):
        raise ValueError("predictor_versions keys and values must not be empty")
    if not isinstance(payload.get("metadata", {}), Mapping):
        raise ValueError("metadata must be an object")
    metadata = dict(payload.get("metadata", {}))
    if "rng_state_before_action" in metadata:
        if not isinstance(metadata["rng_state_before_action"], Mapping):
            raise ValueError("rng_state_before_action must be an object")
        canonical_rng_state = json.dumps(
            metadata["rng_state_before_action"], sort_keys=True, separators=(",", ":")
        )
        observed_rng_hash = hashlib.sha256(canonical_rng_state.encode("utf-8")).hexdigest()
        if observed_rng_hash != rng_state_sha256:
            raise ValueError("rng_state_sha256 does not match rng_state_before_action")
    if "rng_state_before_search" in metadata:
        if not isinstance(metadata["rng_state_before_search"], Mapping):
            raise ValueError("rng_state_before_search must be an object")
        expected_search_hash = require_sha256(
            metadata.get("rng_state_before_search_sha256", ""),
            "rng_state_before_search_sha256",
        )
        canonical_search_state = json.dumps(
            metadata["rng_state_before_search"], sort_keys=True, separators=(",", ":")
        )
        observed_search_hash = hashlib.sha256(
            canonical_search_state.encode("utf-8")
        ).hexdigest()
        if observed_search_hash != expected_search_hash:
            raise ValueError(
                "rng_state_before_search_sha256 does not match rng_state_before_search"
            )
    if target_definition == "post_action_reward":
        required_post_action = {
            "selected_action",
            "post_action_sequence",
            "post_action_raw_reward",
            "post_action_value",
        }
        missing_post_action = sorted(required_post_action - set(metadata))
        if missing_post_action:
            raise ValueError(
                "post_action_reward metadata is missing: "
                + ", ".join(missing_post_action)
            )
        selected_action = metadata["selected_action"]
        if isinstance(selected_action, bool) or not isinstance(selected_action, int):
            raise ValueError("selected_action must be an integer")
        post_action_sequence = validate_sequence(str(metadata["post_action_sequence"]))
        if len(post_action_sequence) != len(sequence):
            raise ValueError("post_action_sequence length differs from sequence")
        if post_action_sequence == sequence:
            raise ValueError("post_action_sequence must differ from the pre-action sequence")
        if apply_action(sequence, selected_action, AMINO_ACIDS) != post_action_sequence:
            raise ValueError(
                "post_action_sequence does not equal applying selected_action to sequence"
            )
        if selected_action < 0 or selected_action >= len(target_policy):
            raise ValueError("selected_action lies outside the action space")
        if target_policy[selected_action] <= 0.0:
            raise ValueError("selected_action must have positive target_policy probability")
        post_action_raw_reward = float(metadata["post_action_raw_reward"])
        post_action_value = float(metadata["post_action_value"])
        if not isfinite(post_action_raw_reward) or not np.isclose(
            post_action_raw_reward, raw_reward, rtol=0.0, atol=1e-12
        ):
            raise ValueError("post_action_raw_reward does not match raw_reward")
        if not isfinite(post_action_value) or not np.isclose(
            post_action_value, target_value, rtol=0.0, atol=1e-12
        ):
            raise ValueError("post_action_value does not match target_value")

    return TrainingExample(
        sequence=sequence,
        target_policy=target_policy,
        target_value=target_value,
        target_definition=target_definition,
        run_id=run_id,
        episode=episode,
        step=step,
        seed=seed,
        rng_state_sha256=rng_state_sha256,
        value_transform=value_transform,
        raw_reward=raw_reward,
        config_sha256=config_sha256,
        model_state_sha256=model_state_sha256,
        surrogate_scores=dict(payload["surrogate_scores"]),
        predictor_versions=predictor_versions,
        metadata=metadata,
    )


def load_training_jsonl(path: str | Path, *, expected_length: int | None = None) -> list[TrainingExample]:
    path = Path(path)
    examples: list[TrainingExample] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                example = example_from_mapping(payload, expected_length=expected_length)
            except Exception as exc:
                raise ValueError(f"invalid training record at {path}:{line_number}: {exc}") from exc
            if expected_length is None:
                expected_length = len(example.sequence)
            examples.append(example)
    if not examples:
        raise ValueError(f"training file contains no examples: {path}")
    _validate_target_consistency(examples)
    return examples


def _validate_target_consistency(examples: Sequence[TrainingExample]) -> None:
    definitions: dict[tuple[str, int], str] = {}
    observed_steps: set[tuple[str, int, int]] = set()
    outcomes: dict[tuple[str, int], tuple[float, float, str]] = {}
    run_provenance: dict[str, tuple[str, str, str, str]] = {}
    for example in examples:
        key = (example.run_id, example.episode)
        step_key = (example.run_id, example.episode, example.step)
        if step_key in observed_steps:
            raise ValueError(
                f"duplicate training step {example.run_id!r}/{example.episode}/{example.step}"
            )
        observed_steps.add(step_key)
        predictor_signature = json.dumps(
            dict(example.predictor_versions), sort_keys=True, separators=(",", ":")
        )
        transform_signature = json.dumps(
            dict(example.value_transform), sort_keys=True, separators=(",", ":")
        )
        observed_provenance = (
            example.config_sha256,
            predictor_signature,
            example.target_definition,
            transform_signature,
        )
        expected_provenance = run_provenance.setdefault(
            example.run_id, observed_provenance
        )
        if expected_provenance != observed_provenance:
            raise ValueError(
                f"run {example.run_id!r} mixes configuration, predictor provenance, "
                "target definitions, or value transforms"
            )
        previous_definition = definitions.setdefault(key, example.target_definition)
        if previous_definition != example.target_definition:
            raise ValueError(
                f"episode {example.run_id!r}/{example.episode} mixes target definitions"
            )
        if example.target_definition != "episode_final_reward":
            continue
        observed = outcomes.setdefault(
            key,
            (example.raw_reward, example.target_value, transform_signature),
        )
        if (
            not np.isclose(example.raw_reward, observed[0], rtol=0.0, atol=1e-12)
            or not np.isclose(example.target_value, observed[1], rtol=0.0, atol=1e-12)
            or transform_signature != observed[2]
        ):
            raise ValueError(
                f"episode {example.run_id!r}/{example.episode} contains inconsistent outcome targets"
            )


def example_to_mapping(example: TrainingExample, *, sparse_policy: bool = True) -> dict[str, Any]:
    if sparse_policy:
        policy: list[float] | dict[str, float] = {
            str(action): probability
            for action, probability in enumerate(example.target_policy)
            if probability != 0.0
        }
    else:
        policy = list(example.target_policy)
    return {
        "schema_version": TRAINING_SCHEMA_VERSION,
        "run_id": example.run_id,
        "episode": example.episode,
        "step": example.step,
        "seed": example.seed,
        "rng_state_sha256": example.rng_state_sha256,
        "sequence": example.sequence,
        "target_policy": policy,
        "target_value": example.target_value,
        "target_definition": example.target_definition,
        "value_transform": dict(example.value_transform),
        "raw_reward": example.raw_reward,
        "config_sha256": example.config_sha256,
        "model_state_sha256": example.model_state_sha256,
        "surrogate_scores": dict(example.surrogate_scores),
        "predictor_versions": dict(example.predictor_versions),
        "metadata": dict(example.metadata),
    }


def write_training_jsonl(
    examples: Iterable[TrainingExample], path: str | Path, *, sparse_policy: bool = True
) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    source_examples = list(examples)
    if not source_examples:
        raise ValueError("refusing to write an empty training file")
    normalized_mappings: list[dict[str, Any]] = []
    validated_examples: list[TrainingExample] = []
    expected_length: int | None = None
    transform_signature: str | None = None
    for example in source_examples:
        mapping = example_to_mapping(example, sparse_policy=sparse_policy)
        validated = example_from_mapping(mapping, expected_length=expected_length)
        if expected_length is None:
            expected_length = validated.sequence_length
        current_transform = json.dumps(
            dict(validated.value_transform), sort_keys=True, separators=(",", ":")
        )
        if transform_signature is None:
            transform_signature = current_transform
        elif current_transform != transform_signature:
            raise ValueError("all records in one training file must use the same value transform")
        validated_examples.append(validated)
        normalized_mappings.append(
            example_to_mapping(validated, sparse_policy=sparse_policy)
        )
    _validate_target_consistency(validated_examples)

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            for mapping in normalized_mappings:
                handle.write(json.dumps(mapping, sort_keys=True))
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return len(normalized_mappings)


def stack_examples(examples: Sequence[TrainingExample]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not examples:
        raise ValueError("at least one training example is required")
    length = len(examples[0].sequence)
    for example in examples:
        if len(example.sequence) != length:
            raise ValueError("all sequences in a training batch must have the same length")
    _validate_target_consistency(examples)
    transforms = {json.dumps(dict(example.value_transform), sort_keys=True) for example in examples}
    if len(transforms) != 1:
        raise ValueError("all training examples must use the same value transform")
    states = np.stack([one_hot(example.sequence) for example in examples]).astype(np.float32)
    policies = np.asarray([example.target_policy for example in examples], dtype=np.float32)
    values = np.asarray([example.target_value for example in examples], dtype=np.float32)
    return states, policies, values
