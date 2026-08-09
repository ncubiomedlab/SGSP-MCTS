"""Surrogate evaluator interfaces with caching and provenance."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .encoding import validate_sequence
from .ngram import NgramKLDivergence
from .reward import SurrogateScores


class Evaluator(Protocol):
    def evaluate(self, sequence: str) -> SurrogateScores: ...


def scores_from_mapping(
    payload: dict,
    *,
    kl_divergence: float | None = None,
    require_mic_unit: bool = False,
) -> SurrogateScores:
    if require_mic_unit and payload.get("mic_unit") != "ug/mL":
        raise ValueError("real predictor output must declare mic_unit as 'ug/mL'")
    resolved_kl = payload.get("kl_divergence") if kl_divergence is None else kl_divergence
    if resolved_kl is None:
        raise ValueError("kl_divergence is required unless an n-gram scorer is configured")
    scores = SurrogateScores(
        sequence=validate_sequence(str(payload["sequence"])),
        mic={str(k): float(v) for k, v in dict(payload["mic"]).items()},
        plddt=float(payload["plddt"]),
        amp_probability=float(payload["amp_probability"]),
        hemolysis_score=float(payload["hemolysis_score"]),
        kl_divergence=float(resolved_kl),
        predictor_versions={str(k): str(v) for k, v in dict(payload.get("predictor_versions", {})).items()},
    )
    scores.validate()
    return scores


class CommandEvaluator:
    """Run a predictor command using the documented JSON stdin/stdout contract."""

    def __init__(
        self,
        command: list[str],
        timeout_seconds: int = 1800,
        *,
        ngram_scorer: NgramKLDivergence | None = None,
    ):
        if not command:
            raise ValueError("command must not be empty")
        self.command = list(command)
        self.timeout_seconds = timeout_seconds
        self.ngram_scorer = ngram_scorer

    def evaluate(self, sequence: str) -> SurrogateScores:
        sequence = validate_sequence(sequence)
        completed = subprocess.run(
            self.command,
            input=json.dumps({"sequence": sequence}) + "\n",
            text=True,
            capture_output=True,
            check=True,
            timeout=self.timeout_seconds,
        )
        payload = json.loads(completed.stdout)
        kl_divergence = self.ngram_scorer(sequence) if self.ngram_scorer else None
        if self.ngram_scorer:
            versions = dict(payload.get("predictor_versions", {}))
            versions["n-gram-reference"] = self.ngram_scorer.version
            payload["predictor_versions"] = versions
        scores = scores_from_mapping(
            payload,
            kl_divergence=kl_divergence,
            require_mic_unit=True,
        )
        if scores.sequence != sequence:
            raise ValueError("predictor returned scores for a different sequence")
        return scores


class CsvLookupEvaluator:
    """Replay exact study-generated surrogate outputs from a CSV."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._scores: dict[str, SurrogateScores] = {}
        with self.path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                mic = {k[4:]: float(v) for k, v in row.items() if k.startswith("mic_") and v not in (None, "")}
                payload = {
                    "sequence": row["sequence"],
                    "mic": mic,
                    "plddt": row["plddt"],
                    "amp_probability": row["amp_probability"],
                    "hemolysis_score": row["hemolysis_score"],
                    "kl_divergence": row["kl_divergence"],
                    "predictor_versions": json.loads(row.get("predictor_versions_json") or "{}"),
                }
                scores = scores_from_mapping(payload)
                if scores.sequence in self._scores:
                    raise ValueError(f"duplicate sequence in lookup: {scores.sequence}")
                self._scores[scores.sequence] = scores

    def evaluate(self, sequence: str) -> SurrogateScores:
        sequence = validate_sequence(sequence)
        try:
            return self._scores[sequence]
        except KeyError as exc:
            raise KeyError(f"no stored surrogate scores for {sequence}") from exc


class StudyCandidateCsvEvaluator:
    """Replay the bundled 1,499-row candidate-evaluation table.

    This adapter exists for inspection and reward verification. The table does
    not contain MCTS visit policies or enough neighboring sequences to drive a
    new search episode.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        version = f"study-candidate-table:sha256:{digest}"
        self._scores: dict[str, SurrogateScores] = {}
        with self.path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                sequence = validate_sequence(row["peptide"])
                amp_text = row["amp_score"].strip()
                if not (amp_text.startswith("[") and amp_text.endswith("]")):
                    raise ValueError("legacy amp_score must retain its one-element bracket form")
                scores = SurrogateScores(
                    sequence=sequence,
                    mic={"Sa": float(row["mic_sa"]), "Ec": float(row["mic_ecoli"])},
                    plddt=float(row["plddt"]),
                    amp_probability=float(amp_text[1:-1]),
                    hemolysis_score=float(row["toxicity_score"]),
                    kl_divergence=float(row["n_gram_kl_div"]),
                    predictor_versions={"retained-study-table": version},
                )
                scores.validate()
                if sequence in self._scores:
                    raise ValueError(f"duplicate sequence in study table: {sequence}")
                self._scores[sequence] = scores

    def evaluate(self, sequence: str) -> SurrogateScores:
        sequence = validate_sequence(sequence)
        try:
            return self._scores[sequence]
        except KeyError as exc:
            raise KeyError(f"no retained candidate evaluation for {sequence}") from exc


class CachedEvaluator:
    def __init__(self, evaluator: Evaluator):
        self.evaluator = evaluator
        self.cache: dict[str, SurrogateScores] = {}

    def evaluate(self, sequence: str) -> SurrogateScores:
        sequence = validate_sequence(sequence)
        if sequence not in self.cache:
            self.cache[sequence] = self.evaluator.evaluate(sequence)
        return self.cache[sequence]


@dataclass
class DeterministicSmokeEvaluator:
    """Synthetic evaluator for software tests only; not a scientific model."""

    def evaluate(self, sequence: str) -> SurrogateScores:
        sequence = validate_sequence(sequence)
        digest = hashlib.sha256(sequence.encode("ascii")).digest()
        cationic = (sequence.count("K") + sequence.count("R")) / len(sequence)
        hydrophobic = sum(sequence.count(x) for x in "AVLIFWMY") / len(sequence)
        jitter = int.from_bytes(digest[:2], "big") / 65535.0
        return SurrogateScores(
            sequence=sequence,
            mic={"Sa": max(0.25, 32.0 * (1.0 - cationic)), "Ec": max(0.25, 40.0 * (1.0 - cationic))},
            plddt=min(100.0, 50.0 + 40.0 * hydrophobic + 5.0 * jitter),
            amp_probability=min(1.0, 0.2 + 1.6 * cationic),
            hemolysis_score=min(1.0, max(0.0, 1.4 * hydrophobic - 0.5)),
            kl_divergence=max(0.0, abs(cationic - 0.25) + 0.1 * jitter),
            predictor_versions={"all": "SYNTHETIC_SMOKE_TEST_ONLY"},
        )
