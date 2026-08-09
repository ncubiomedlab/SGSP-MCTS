#!/usr/bin/env python3
"""Collect SGSP-MCTS training records with a synthetic or command evaluator."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import torch


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from sgsp_mcts.evaluators import CachedEvaluator, CommandEvaluator, DeterministicSmokeEvaluator  # noqa: E402
from sgsp_mcts.encoding import validate_sequence  # noqa: E402
from sgsp_mcts.network import PolicyValueNetwork  # noqa: E402
from sgsp_mcts.ngram import NgramKLDivergence  # noqa: E402
from sgsp_mcts.provenance import require_safe_output_path, verify_source_manifest  # noqa: E402
from sgsp_mcts.reward import RewardConfig  # noqa: E402
from sgsp_mcts.self_play import SelfPlayCollector, SelfPlayConfig  # noqa: E402
from sgsp_mcts.training_data import sha256_file  # noqa: E402
from sgsp_mcts.trainer import PolicyValueTrainer, model_state_sha256, seed_everything  # noqa: E402


def load_reward(path: Path) -> RewardConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {"mic_weights", "plddt_weight", "amp_weight", "hemolysis_weight", "kl_weight"}
    optional = {"missing_mic_policy"}
    metadata_fields = {"status", "schema_version", "observed_column_signs"}
    top_level_allowed = (
        {"reward"} | metadata_fields
        if "reward" in payload
        else required | optional | metadata_fields
    )
    unknown_top = set(payload) - top_level_allowed
    if unknown_top:
        raise ValueError("unknown reward configuration fields: " + ", ".join(sorted(unknown_top)))
    if "schema_version" in payload and str(payload["schema_version"]) != "1.0":
        raise ValueError("unsupported reward configuration schema_version")
    reward = payload.get("reward", payload)
    reward = {key: value for key, value in reward.items() if key not in metadata_fields}
    missing = required - set(reward)
    unknown_reward = set(reward) - required - optional
    if missing or unknown_reward:
        raise ValueError(
            "reward configuration keys differ from the required set; missing="
            + ",".join(sorted(missing))
            + "; unknown="
            + ",".join(sorted(unknown_reward))
        )
    config = RewardConfig(
        mic_weights=reward["mic_weights"],
        plddt_weight=reward["plddt_weight"],
        amp_weight=reward["amp_weight"],
        hemolysis_weight=reward["hemolysis_weight"],
        kl_weight=reward["kl_weight"],
        missing_mic_policy=reward.get("missing_mic_policy", "error"),
    )
    config.validate()
    return config


def load_self_play(path: Path) -> SelfPlayConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    fields = set(SelfPlayConfig.__dataclass_fields__)
    unknown = set(payload) - fields - {"status"}
    if unknown:
        raise ValueError("unknown self-play configuration fields: " + ", ".join(sorted(unknown)))
    config = SelfPlayConfig(**{key: value for key, value in payload.items() if key in fields})
    config.validate()
    return config


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def atomic_save_state_dict(path: Path, model: PolicyValueNetwork) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary_path = Path(handle.name)
        torch.save(model.state_dict(), temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-sequence", action="append", required=True)
    parser.add_argument("--self-play-config", required=True, type=Path)
    parser.add_argument("--reward-config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--run-manifest",
        type=Path,
        help="run manifest JSON (default: OUTPUT.run.json)",
    )
    parser.add_argument(
        "--initial-model-output",
        type=Path,
        help="randomly initialized state_dict (default: OUTPUT.initial_model.pt)",
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint", type=Path, help="corrected-format checkpoint; omit for random initialization")
    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help="required with --checkpoint; full trainer checkpoints use pickle deserialization",
    )
    parser.add_argument(
        "--ngram-reference",
        type=Path,
        default=PACKAGE_ROOT / "data/derived/high_activity_ngram_distribution.json",
        help="1--3-gram reference used to compute KL divergence for a real evaluator",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic-smoke", action="store_true")
    group.add_argument(
        "--evaluator-command-json",
        help="JSON array command implementing the stdin/stdout contract in README.md",
    )
    args = parser.parse_args()

    if args.run_manifest is None:
        args.run_manifest = Path(str(args.output) + ".run.json")
    if not args.checkpoint and args.initial_model_output is None:
        args.initial_model_output = Path(str(args.output) + ".initial_model.pt")
    if args.checkpoint and args.initial_model_output is not None:
        parser.error("--initial-model-output is only valid for random initialization")

    if args.checkpoint and not args.trust_checkpoint:
        parser.error("--trust-checkpoint is required with --checkpoint")
    protected_inputs = {args.self_play_config.resolve(), args.reward_config.resolve()}
    if args.checkpoint:
        protected_inputs.add(args.checkpoint.resolve())
    if args.ngram_reference:
        protected_inputs.add(args.ngram_reference.resolve())
    output_paths = {args.output.resolve(), args.run_manifest.resolve()}
    if args.initial_model_output:
        output_paths.add(args.initial_model_output.resolve())
    if len(output_paths) != 2 + int(args.initial_model_output is not None):
        parser.error("training records, run manifest, and initial model must use different paths")
    if output_paths & protected_inputs:
        parser.error("outputs must not overwrite an input configuration, model, or n-gram reference")
    for output_path in output_paths:
        try:
            require_safe_output_path(output_path, PACKAGE_ROOT)
        except ValueError as exc:
            parser.error(str(exc))
    source_tree_manifest_sha256 = verify_source_manifest(PACKAGE_ROOT)

    self_play_config = load_self_play(args.self_play_config)
    reward_config = load_reward(args.reward_config)
    start_sequences = [validate_sequence(sequence) for sequence in args.start_sequence]
    length = len(start_sequences[0])
    if any(len(sequence) != length for sequence in start_sequences):
        raise ValueError("all start sequences must have the same length")
    seed_everything(self_play_config.seed)

    if args.checkpoint:
        trainer = PolicyValueTrainer.from_checkpoint(
            args.checkpoint,
            device="auto",
            trust_checkpoint=args.trust_checkpoint,
        )
        if trainer.config.sequence_length != length:
            raise ValueError("checkpoint sequence length differs from the start sequence")
        expected_transform = self_play_config.value_transform().to_mapping()
        if trainer.value_transform is not None and trainer.value_transform != expected_transform:
            raise ValueError("checkpoint value transform differs from the self-play configuration")
        model = trainer.model
        model_state_hash = model_state_sha256(model)
        input_checkpoint_file_sha256 = sha256_file(args.checkpoint)
        device = str(trainer.device)
    else:
        model = PolicyValueNetwork(length)
        model_state_hash = model_state_sha256(model)
        input_checkpoint_file_sha256 = None
        device = "cpu"
        atomic_save_state_dict(args.initial_model_output, model)

    if args.synthetic_smoke:
        evaluator = DeterministicSmokeEvaluator()
    else:
        command = json.loads(args.evaluator_command_json)
        if not isinstance(command, list) or not command or not all(isinstance(item, str) for item in command):
            raise ValueError("--evaluator-command-json must decode to a non-empty array of strings")
        evaluator = CommandEvaluator(
            command,
            ngram_scorer=NgramKLDivergence.from_json(args.ngram_reference),
        )
    evaluator_descriptor = (
        {"kind": "synthetic_smoke", "version": "DeterministicSmokeEvaluator-v1"}
        if args.synthetic_smoke
        else {
            "kind": "command",
            "executable": Path(command[0]).name,
            "argument_count": len(command) - 1,
            "command_argv_sha256": hashlib.sha256(
                json.dumps(command, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "command_file_sha256": [
                {
                    "argument_index": index,
                    "name": Path(argument).name,
                    "sha256": sha256_file(argument),
                }
                for index, argument in enumerate(command)
                if Path(argument).is_file()
            ],
            "ngram_reference_sha256": sha256_file(args.ngram_reference),
        }
    )
    config_bundle = {
        "self_play": json.loads(args.self_play_config.read_text(encoding="utf-8")),
        "reward": json.loads(args.reward_config.read_text(encoding="utf-8")),
        "evaluator": evaluator_descriptor,
        "start_sequences": start_sequences,
    }
    combined_config_sha256 = hashlib.sha256(
        json.dumps(config_bundle, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    collector = SelfPlayCollector(
        model,
        CachedEvaluator(evaluator),
        reward_config,
        self_play_config,
        device=device,
    )
    count = collector.collect_to_jsonl(
        start_sequences,
        args.output,
        run_id=args.run_id,
        config_sha256=combined_config_sha256,
        model_state_sha256=model_state_hash,
    )
    result = {
        "records": count,
        "output": str(args.output),
        "output_sha256": sha256_file(args.output),
        "run_id": args.run_id,
        "combined_config_sha256": combined_config_sha256,
        "reward_config_sha256": sha256_file(args.reward_config),
        "self_play_config_sha256": sha256_file(args.self_play_config),
        "model_state_sha256": model_state_hash,
        "input_checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "input_checkpoint_file_sha256": input_checkpoint_file_sha256,
        "initial_model": str(args.initial_model_output) if args.initial_model_output else None,
        "initial_model_file_sha256": (
            sha256_file(args.initial_model_output) if args.initial_model_output else None
        ),
        "predictor_versions": dict(collector.objective.predictor_versions or {}),
        "source_tree_manifest_sha256": source_tree_manifest_sha256,
        "config_bundle": config_bundle,
    }
    atomic_write_json(args.run_manifest, result)
    result["run_manifest"] = str(args.run_manifest)
    result["run_manifest_sha256"] = sha256_file(args.run_manifest)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
