#!/usr/bin/env python3
"""Load the retained legacy checkpoint with its exact legacy architecture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from sgsp_mcts.legacy_network import load_legacy_checkpoint  # noqa: E402
from sgsp_mcts.training_data import sha256_file  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint",
        nargs="?",
        type=Path,
        default=PACKAGE_ROOT / "models/policy_value_legacy/policy_value_net_batch_920.pth",
    )
    parser.add_argument(
        "--expected-sha256",
        default="8db1b051deccd85ad219500841e732b0090a5b5b68f52730fd0f6e4fa548df6c",
        help="expected file hash; verified before safe weight-only loading",
    )
    args = parser.parse_args()
    observed_sha256 = sha256_file(args.checkpoint)
    if observed_sha256 != args.expected_sha256:
        raise ValueError(
            f"checkpoint SHA-256 mismatch: expected {args.expected_sha256}, observed {observed_sha256}"
        )
    model = load_legacy_checkpoint(args.checkpoint, sequence_length=24)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(json.dumps({
        "checkpoint": str(args.checkpoint),
        "sha256": observed_sha256,
        "sequence_length": 24,
        "parameter_count": parameters,
        "status": "retained legacy checkpoint; not corrected or documented final",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
