"""Named surrogate scores and scalar reward decomposition."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Mapping


@dataclass(frozen=True)
class SurrogateScores:
    sequence: str
    mic: Mapping[str, float]
    plddt: float
    amp_probability: float
    hemolysis_score: float
    kl_divergence: float
    predictor_versions: Mapping[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        scalars = {
            "plddt": self.plddt,
            "amp_probability": self.amp_probability,
            "hemolysis_score": self.hemolysis_score,
            "kl_divergence": self.kl_divergence,
        }
        for name, value in scalars.items():
            if not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if not 0.0 <= float(self.plddt) <= 100.0:
            raise ValueError("pLDDT must be on the 0-100 scale")
        for name in ("amp_probability", "hemolysis_score"):
            if not 0.0 <= float(getattr(self, name)) <= 1.0:
                raise ValueError(f"{name} must be in [0,1]")
        if float(self.kl_divergence) < 0.0:
            raise ValueError("kl_divergence must be non-negative")
        for endpoint, value in self.mic.items():
            if not endpoint or not isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"invalid MIC for {endpoint!r}")


@dataclass(frozen=True)
class RewardConfig:
    mic_weights: Mapping[str, float]
    plddt_weight: float
    amp_weight: float
    hemolysis_weight: float
    kl_weight: float
    missing_mic_policy: str = "error"

    def validate(self) -> None:
        if self.missing_mic_policy not in {"omit", "error"}:
            raise ValueError("missing_mic_policy must be 'omit' or 'error'")
        for endpoint, weight in self.mic_weights.items():
            if not endpoint:
                raise ValueError("MIC endpoint names must not be empty")
            if not isfinite(float(weight)) or float(weight) < 0.0:
                raise ValueError(f"MIC weight for {endpoint!r} must be finite and non-negative")
        for name in ("plddt_weight", "amp_weight", "hemolysis_weight", "kl_weight"):
            value = float(getattr(self, name))
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class RewardResult:
    mic_component: float
    plddt_component: float
    amp_component: float
    hemolysis_component: float
    kl_component: float
    total_reward: float


def calculate_reward(scores: SurrogateScores, config: RewardConfig) -> RewardResult:
    """Compute the maintained named-endpoint scalarization.

    Positive components reward low MIC, pLDDT, and MIC-support probability;
    negative components penalize hemolysis and KL divergence. Summing named
    MIC endpoints is an explicit extension of the manuscript's single MIC
    term and matches the recovered Sa/Ec candidate-table formula.
    """
    scores.validate()
    config.validate()
    missing_endpoints = sorted(
        endpoint for endpoint, weight in config.mic_weights.items()
        if float(weight) != 0.0 and endpoint not in scores.mic
    )
    if missing_endpoints and config.missing_mic_policy == "error":
        raise ValueError(
            "missing MIC scores for non-zero-weight endpoints: "
            + ", ".join(missing_endpoints)
        )
    mic_component = sum(
        float(weight) / (1.0 + float(scores.mic[endpoint]))
        for endpoint, weight in config.mic_weights.items()
        if float(weight) != 0.0 and endpoint in scores.mic
    )
    plddt_component = float(config.plddt_weight) * float(scores.plddt)
    amp_component = float(config.amp_weight) * float(scores.amp_probability)
    hemolysis_component = -float(config.hemolysis_weight) * float(scores.hemolysis_score)
    kl_component = -float(config.kl_weight) * float(scores.kl_divergence)
    total = mic_component + plddt_component + amp_component + hemolysis_component + kl_component
    return RewardResult(
        mic_component=mic_component,
        plddt_component=plddt_component,
        amp_component=amp_component,
        hemolysis_component=hemolysis_component,
        kl_component=kl_component,
        total_reward=total,
    )
