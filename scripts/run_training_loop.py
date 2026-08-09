#!/usr/bin/env python3
"""Run iterative SGSP-MCTS collect--update cycles with high-score restarts."""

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

from sgsp_mcts.encoding import validate_sequence  # noqa: E402
from sgsp_mcts.evaluators import (  # noqa: E402
    CachedEvaluator,
    CommandEvaluator,
    DeterministicSmokeEvaluator,
)
from sgsp_mcts.ngram import NgramKLDivergence  # noqa: E402
from sgsp_mcts.provenance import require_safe_output_path, verify_source_manifest  # noqa: E402
from sgsp_mcts.reward import RewardConfig  # noqa: E402
from sgsp_mcts.self_play import SelfPlayCollector, SelfPlayConfig  # noqa: E402
from sgsp_mcts.trainer import (  # noqa: E402
    PolicyValueTrainer,
    model_state_sha256,
    seed_everything,
    trainer_config_from_json,
)
from sgsp_mcts.training_data import (  # noqa: E402
    load_training_jsonl,
    sha256_file,
    write_training_jsonl,
)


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


def atomic_save_state_dict(path: Path, model: torch.nn.Module) -> None:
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


def load_reward_config(path: Path) -> RewardConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    reward = payload.get("reward", payload)
    allowed = {
        "mic_weights",
        "plddt_weight",
        "amp_weight",
        "hemolysis_weight",
        "kl_weight",
        "missing_mic_policy",
    }
    unknown = set(reward) - allowed
    missing = allowed - {"missing_mic_policy"} - set(reward)
    if unknown or missing:
        raise ValueError(
            f"invalid reward keys; missing={sorted(missing)}; unknown={sorted(unknown)}"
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


def load_self_play_config(path: Path) -> SelfPlayConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    fields = set(SelfPlayConfig.__dataclass_fields__)
    unknown = set(payload) - fields - {"status"}
    if unknown:
        raise ValueError("unknown self-play fields: " + ", ".join(sorted(unknown)))
    config = SelfPlayConfig(**{key: value for key, value in payload.items() if key in fields})
    config.validate()
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-sequence", action="append", required=True)
    parser.add_argument("--self-play-config", type=Path, required=True)
    parser.add_argument("--reward-config", type=Path, required=True)
    parser.add_argument("--trainer-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--iterations",
        type=int,
        default=2,
        help="iterations to run in this invocation (additional iterations with --resume)",
    )
    parser.add_argument("--episodes-per-seed", type=int, default=1)
    parser.add_argument("--restart-pool-size", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--replay-input", type=Path)
    parser.add_argument("--trust-checkpoint", action="store_true")
    parser.add_argument(
        "--ngram-reference",
        type=Path,
        default=PACKAGE_ROOT / "data/derived/high_activity_ngram_distribution.json",
    )
    evaluator_group = parser.add_mutually_exclusive_group(required=True)
    evaluator_group.add_argument("--synthetic-smoke", action="store_true")
    evaluator_group.add_argument("--evaluator-command-json")
    args = parser.parse_args()

    if args.iterations <= 0 or args.episodes_per_seed <= 0:
        parser.error("--iterations and --episodes-per-seed must be positive")
    if args.resume and not args.trust_checkpoint:
        parser.error("--trust-checkpoint is required with --resume")
    if args.resume and args.replay_input:
        parser.error("--replay-input initializes a new run and cannot be combined with --resume")

    start_sequences = [validate_sequence(item) for item in args.start_sequence]
    sequence_length = len(start_sequences[0])
    if any(len(item) != sequence_length for item in start_sequences):
        parser.error("all start sequences in one run must have the same length")
    restart_pool_size = args.restart_pool_size or len(start_sequences)
    if restart_pool_size <= 0:
        parser.error("--restart-pool-size must be positive")

    self_play_config = load_self_play_config(args.self_play_config)
    reward_config = load_reward_config(args.reward_config)
    trainer_config = trainer_config_from_json(args.trainer_config)
    if trainer_config.sequence_length != sequence_length:
        parser.error("trainer sequence_length differs from the start sequences")
    seed_everything(self_play_config.seed, trainer_config.deterministic_algorithms)

    if args.synthetic_smoke:
        evaluator = CachedEvaluator(DeterministicSmokeEvaluator())
        evaluator_descriptor = {
            "kind": "synthetic_smoke",
            "version": "DeterministicSmokeEvaluator-v1",
        }
    else:
        command = json.loads(args.evaluator_command_json)
        if not isinstance(command, list) or not command or not all(
            isinstance(item, str) for item in command
        ):
            parser.error("--evaluator-command-json must be a non-empty JSON array of strings")
        ngram_scorer = NgramKLDivergence.from_json(args.ngram_reference)
        evaluator = CachedEvaluator(
            CommandEvaluator(command, ngram_scorer=ngram_scorer)
        )
        evaluator_descriptor = {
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

    config_bundle = {
        "self_play": json.loads(args.self_play_config.read_text(encoding="utf-8")),
        "reward": json.loads(args.reward_config.read_text(encoding="utf-8")),
        "trainer": json.loads(args.trainer_config.read_text(encoding="utf-8")),
        "evaluator": evaluator_descriptor,
        "initial_start_sequences": start_sequences,
        "episodes_per_seed": args.episodes_per_seed,
        "restart_pool_size": restart_pool_size,
    }
    config_sha256 = hashlib.sha256(
        json.dumps(config_bundle, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    output_dir = args.output_dir
    try:
        require_safe_output_path(output_dir, PACKAGE_ROOT)
    except ValueError as exc:
        parser.error(str(exc))
    manifest_path = output_dir / "run_manifest.json"
    initial_state_path = output_dir / "checkpoints" / "initial_model_state.pt"
    source_tree_manifest_sha256 = verify_source_manifest(PACKAGE_ROOT)
    prior_manifest: dict | None = None

    if args.resume:
        if not manifest_path.is_file():
            raise ValueError("--resume requires the existing output-dir run_manifest.json")
        prior_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prior_manifest.get("schema_version") != "1.1":
            raise ValueError("unsupported run manifest schema for resume")
        if prior_manifest.get("run_id") != args.run_id:
            raise ValueError("run manifest run_id differs from --run-id")
        if prior_manifest.get("config_sha256") != config_sha256:
            raise ValueError("run manifest configuration differs from this invocation")
        if prior_manifest.get("source_tree_manifest_sha256") != source_tree_manifest_sha256:
            raise ValueError("source tree changed since the run manifest was written")
        iteration_records = list(prior_manifest.get("iterations", []))
        if not iteration_records:
            raise ValueError("resume manifest contains no completed iterations")
        latest = iteration_records[-1]
        if sha256_file(args.resume) != latest.get("checkpoint_file_sha256"):
            raise ValueError("--resume is not the latest checkpoint recorded by the manifest")
        trainer = PolicyValueTrainer.from_checkpoint(
            args.resume,
            device=trainer_config.device,
            trust_checkpoint=True,
        )
        if trainer.config != trainer_config:
            raise ValueError("resume checkpoint trainer configuration differs")
        if trainer.run_id != args.run_id:
            raise ValueError("resume checkpoint run_id differs from --run-id")
        if trainer.config_sha256 != config_sha256:
            raise ValueError("resume checkpoint run-configuration checksum differs")
        replay_relative = Path(str(prior_manifest["training_data_path"]))
        replay_path = (output_dir / replay_relative).resolve()
        if not replay_path.is_relative_to(output_dir.resolve()):
            raise ValueError("manifest training_data_path escapes output-dir")
        if sha256_file(replay_path) != prior_manifest.get("training_data_sha256"):
            raise ValueError("latest replay file differs from the run manifest")
        if trainer.training_data_sha256 != sha256_file(replay_path):
            raise ValueError("resume checkpoint and replay file hashes differ")
        replay_examples = load_training_jsonl(
            replay_path, expected_length=sequence_length
        )
        current_starts = [
            validate_sequence(item) for item in latest.get("restart_sequences", [])
        ]
        if not current_starts or any(len(item) != sequence_length for item in current_starts):
            raise ValueError("resume manifest has no valid restart sequence pool")
        first_iteration = int(latest["iteration"]) + 1
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ValueError("new-run output-dir must be absent or empty")
        output_dir.mkdir(parents=True, exist_ok=True)
        trainer = PolicyValueTrainer(trainer_config)
        replay_examples = (
            load_training_jsonl(args.replay_input, expected_length=sequence_length)
            if args.replay_input
            else []
        )
        if replay_examples and {item.run_id for item in replay_examples} != {args.run_id}:
            raise ValueError("replay-input run_id differs from --run-id")
        if replay_examples and {
            item.config_sha256 for item in replay_examples
        } != {config_sha256}:
            raise ValueError("replay-input run configuration differs from the current run")
        atomic_save_state_dict(initial_state_path, trainer.model)
        current_starts = list(start_sequences)
        iteration_records = []
        first_iteration = 1

    episode_counter = max((item.episode for item in replay_examples), default=-1) + 1
    collector = SelfPlayCollector(
        trainer.model,
        evaluator,
        reward_config,
        self_play_config,
        device=str(trainer.device),
    )
    if prior_manifest is not None:
        collector.rng.bit_generator.state = prior_manifest["collector_rng_state"]

    for iteration in range(first_iteration, first_iteration + args.iterations):
        pre_collection_model_sha256 = model_state_sha256(trainer.model)
        new_examples = []
        restart_candidates: list[tuple[float, str]] = []
        for start_sequence in current_starts:
            episode_start = start_sequence
            for _ in range(args.episodes_per_seed):
                episode_records = collector.collect_episode(
                    episode_start,
                    run_id=args.run_id,
                    episode=episode_counter,
                    config_sha256=config_sha256,
                    model_state_sha256=pre_collection_model_sha256,
                )
                episode_counter += 1
                new_examples.extend(episode_records)
                final_metadata = episode_records[-1].metadata
                restart_candidates.append(
                    (
                        float(final_metadata["episode_best_raw_reward"]),
                        str(final_metadata["episode_best_sequence"]),
                    )
                )
                episode_start = str(final_metadata["episode_best_sequence"])

        prior_versions = (
            dict(prior_manifest.get("predictor_versions", {}))
            if prior_manifest is not None
            else {}
        )
        observed_versions = dict(collector.objective.predictor_versions or {})
        if prior_versions and prior_versions != observed_versions:
            raise ValueError("predictor versions changed while resuming the run")
        candidate_examples = [*replay_examples, *new_examples]
        replay_path = output_dir / "replay" / f"iteration_{iteration:04d}.jsonl"
        checkpoint_path = output_dir / "checkpoints" / f"iteration_{iteration:04d}.pt"
        if replay_path.exists() or checkpoint_path.exists():
            raise FileExistsError(
                f"iteration {iteration} output already exists; inspect an interrupted run"
            )
        write_training_jsonl(candidate_examples, replay_path)
        history_before = trainer.completed_epochs
        trainer.fit(candidate_examples, epochs=trainer_config.epochs)
        trainer.save_checkpoint(
            checkpoint_path,
            training_data_path=replay_path,
            run_id=args.run_id,
            config_sha256=config_sha256,
            allow_training_data_update=True,
        )
        ranked = sorted(restart_candidates, key=lambda item: item[0], reverse=True)
        unique_starts: list[str] = []
        for _, sequence in ranked:
            if sequence not in unique_starts:
                unique_starts.append(sequence)
            if len(unique_starts) == restart_pool_size:
                break
        current_starts = unique_starts or current_starts
        replay_examples = candidate_examples
        iteration_records.append(
            {
                "iteration": iteration,
                "new_examples": len(new_examples),
                "replay_examples": len(replay_examples),
                "epochs_before": history_before,
                "epochs_after": trainer.completed_epochs,
                "pre_collection_model_state_sha256": pre_collection_model_sha256,
                "checkpoint": checkpoint_path.relative_to(output_dir).as_posix(),
                "checkpoint_file_sha256": sha256_file(checkpoint_path),
                "training_data_path": replay_path.relative_to(output_dir).as_posix(),
                "training_data_sha256": sha256_file(replay_path),
                "restart_sequences": current_starts,
                "best_restart_reward": ranked[0][0] if ranked else None,
            }
        )
        atomic_write_json(
            manifest_path,
            {
                "schema_version": "1.1",
                "run_id": args.run_id,
                "config_sha256": config_sha256,
                "config_bundle": config_bundle,
                "source_tree_manifest_sha256": source_tree_manifest_sha256,
                "predictor_versions": observed_versions,
                "training_data_path": replay_path.relative_to(output_dir).as_posix(),
                "training_data_sha256": sha256_file(replay_path),
                "checkpoint_path": checkpoint_path.relative_to(output_dir).as_posix(),
                "checkpoint_sha256": sha256_file(checkpoint_path),
                "initial_model_state": (
                    initial_state_path.relative_to(output_dir).as_posix()
                    if initial_state_path.exists()
                    else prior_manifest.get("initial_model_state") if prior_manifest else None
                ),
                "collector_rng_state": collector.rng.bit_generator.state,
                "iterations": iteration_records,
            },
        )

    print(manifest_path.read_text(encoding="utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
