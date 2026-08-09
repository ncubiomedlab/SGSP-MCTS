#!/usr/bin/env python3
"""Template JSON wrapper for pinned AMPActiPred/HemoDL/ESMFold predictors.

Copy this file and implement ``evaluate`` with locally installed, licensed,
version-pinned predictors. Do not replace the exception below with fabricated
scores in a scientific run.
"""

from __future__ import annotations

import json
import sys


def evaluate(sequence: str) -> dict:
    """Return the README payload, including ``mic_unit='ug/mL'`` and versions."""
    raise RuntimeError(
        "Connect locally installed AMPActiPred, HemoDL, ESMFold, and the "
        "MIC-support classifier, then return measured outputs and exact "
        "source/weight versions. Use --synthetic-smoke for software testing."
    )


def main() -> int:
    request = json.loads(sys.stdin.readline())
    sequence = str(request["sequence"]).strip().upper()
    response = evaluate(sequence)
    if response.get("sequence") != sequence:
        raise ValueError("wrapper response must identify the requested sequence")
    print(json.dumps(response, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
