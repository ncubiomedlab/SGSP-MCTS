#!/usr/bin/env python3
"""Train the corrected SGSP-MCTS policy--value network from JSONL records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from sgsp_mcts.training_data import load_training_jsonl, sha256_file  # noqa: E402
from sgsp_mcts.trainer import PolicyValueTrainer, trainer_config_from_json  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="policy--value JSONL training records")
    parser.add_argument("--config", required=True, type=Path, help="trainer JSON configuration")
    parser.add_argument("--checkpoint", required=True, type=Path, help="output checkpoint")
    parser.add_argument("--metrics", type=Path, help="optional JSON metrics output")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", type=Path, help="trusted corrected-format checkpoint to resume")
    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help="required with --resume; full trainer checkpoints use pickle deserialization",
    )
    args = parser.parse_args()

    if args.resume and not args.trust_checkpoint:
        parser.error("--trust-checkpoint is required with --resume")
    resolved_outputs = [args.checkpoint.resolve()]
    if args.metrics:
        resolved_outputs.append(args.metrics.resolve())
    if len(set(resolved_outputs)) != len(resolved_outputs):
        parser.error("--checkpoint and --metrics must be different paths")
    protected_inputs = {args.data.resolve(), args.config.resolve()}
    if args.resume:
        protected_inputs.add(args.resume.resolve())
    if any(path in protected_inputs for path in resolved_outputs):
        parser.error("output paths must not overwrite input data, configuration, or resume checkpoint")

    config = trainer_config_from_json(args.config)
    examples = load_training_jsonl(args.data, expected_length=config.sequence_length)
    config_sha256 = sha256_file(args.config)
    training_data_sha256 = sha256_file(args.data)
    trainer = (
        PolicyValueTrainer.from_checkpoint(
            args.resume,
            device=config.device,
            trust_checkpoint=args.trust_checkpoint,
        )
        if args.resume
        else PolicyValueTrainer(config)
    )
    if args.resume and trainer.config != config:
        raise ValueError("resume checkpoint trainer configuration differs from --config")
    if args.resume and trainer.run_id != args.run_id:
        raise ValueError("resume checkpoint run_id differs from --run-id")
    if args.resume and trainer.config_sha256 != config_sha256:
        raise ValueError("resume checkpoint configuration checksum differs from --config")
    if args.resume and trainer.training_data_sha256 != training_data_sha256:
        raise ValueError("resume checkpoint training-data checksum differs from --data")
    row_run_ids = {example.run_id for example in examples}
    if row_run_ids != {args.run_id}:
        raise ValueError(
            "--run-id must exactly match the single run_id stored in the training records"
        )
    history = trainer.fit(examples, epochs=config.epochs)
    trainer.save_checkpoint(
        args.checkpoint,
        training_data_path=args.data,
        run_id=args.run_id,
        config_sha256=config_sha256,
    )
    result = {
        "run_id": args.run_id,
        "examples": len(examples),
        "completed_epochs": trainer.completed_epochs,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "training_data_sha256": training_data_sha256,
        "config_sha256": config_sha256,
        "last_epoch": history[-1],
    }
    if args.metrics:
        import os
        import tempfile

        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=args.metrics.parent, delete=False
            ) as handle:
                temporary_path = Path(handle.name)
                handle.write(json.dumps(result, indent=2) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, args.metrics)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
