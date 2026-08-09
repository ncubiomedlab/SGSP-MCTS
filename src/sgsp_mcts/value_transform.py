"""Explicit mapping between scalar surrogate reward and tanh value targets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import atanh, isfinite, tanh
from typing import Mapping


@dataclass(frozen=True)
class ValueTransform:
    """Map a raw scalar reward to the value head's ``[-1, 1]`` range.

    The retained study assets do not identify the exact historical transform.
    A corrected run must therefore record ``center`` and ``scale`` explicitly.
    The monotonic tanh mapping preserves reward ordering used by search and
    termination while keeping terminal and learned values on one scale.
    """

    mode: str = "tanh"
    center: float = 0.0
    scale: float = 1.0

    def validate(self) -> None:
        if self.mode != "tanh":
            raise ValueError("the current tanh value head requires mode='tanh'")
        if not isfinite(float(self.center)):
            raise ValueError("value-transform center must be finite")
        if not isfinite(float(self.scale)) or float(self.scale) <= 0.0:
            raise ValueError("value-transform scale must be finite and positive")

    def forward(self, raw_reward: float) -> float:
        self.validate()
        raw_reward = float(raw_reward)
        if not isfinite(raw_reward):
            raise ValueError("raw reward must be finite")
        return float(tanh((raw_reward - float(self.center)) / float(self.scale)))

    def inverse(self, value_target: float) -> float:
        self.validate()
        value_target = float(value_target)
        if not isfinite(value_target) or not -1.0 < value_target < 1.0:
            raise ValueError("inverse transform requires a finite value strictly inside (-1,1)")
        return float(self.center) + float(self.scale) * atanh(value_target)

    def to_mapping(self) -> dict[str, float | str]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> "ValueTransform":
        required = {"mode", "center", "scale"}
        if set(payload) != required:
            missing = sorted(required - set(payload))
            unknown = sorted(set(payload) - required)
            raise ValueError(
                "value transform keys differ from the required set; missing="
                + ",".join(missing)
                + "; unknown="
                + ",".join(unknown)
            )
        transform = cls(
            mode=str(payload["mode"]),
            center=float(payload["center"]),
            scale=float(payload["scale"]),
        )
        transform.validate()
        return transform
