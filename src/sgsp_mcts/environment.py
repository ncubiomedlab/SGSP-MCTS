"""Minimal fixed-length peptide optimization environment.

The class in this module is intentionally predictor-agnostic.  It makes the
state-transition contract auditable: flattened action ``0`` is handled as an
ordinary integer action, every accepted action changes exactly one residue,
and invalid/no-change/reversion attempts terminate the episode explicitly.
The patience counter stops after exactly ten consecutive steps without
improvement by default.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .encoding import AMINO_ACIDS, apply_action, decode_action, legal_actions, validate_sequence


ScoreFn = Callable[[str], float]


@dataclass(frozen=True)
class StepResult:
    action: int
    parent_sequence: str
    sequence: str
    score: float
    improved: bool
    consecutive_no_improvement: int
    terminal: bool
    termination_reason: str | None


@dataclass
class PeptideOptimizationState:
    """A cloneable single-player state suitable for :class:`PUCTSearch`.

    ``stop_on_decrease`` implements the manuscript's immediate-decrease rule.
    The patience rule remains separately visible and is reached after equal
    (or, when ``stop_on_decrease=False``, lower) scores.  Improvement is judged
    against the best score seen in the episode, not merely the preceding step.
    """

    sequence: str
    score_fn: ScoreFn = field(repr=False, compare=False)
    patience: int = 10
    stop_on_decrease: bool = True
    improvement_tolerance: float = 0.0
    history: set[str] = field(default_factory=set)
    best_score: float | None = None
    best_sequence: str | None = None
    current_score: float | None = None
    consecutive_no_improvement: int = 0
    steps: int = 0
    termination_reason: str | None = None

    def __post_init__(self) -> None:
        self.sequence = validate_sequence(self.sequence)
        if self.patience <= 0:
            raise ValueError("patience must be positive")
        if self.improvement_tolerance < 0:
            raise ValueError("improvement_tolerance must be non-negative")
        self.history = set(self.history)
        self.history.add(self.sequence)
        if self.current_score is None:
            self.current_score = float(self.score_fn(self.sequence))
        else:
            self.current_score = float(self.current_score)
        if self.best_score is None:
            self.best_score = self.current_score
        else:
            self.best_score = float(self.best_score)
        if self.best_sequence is None:
            self.best_sequence = self.sequence
        else:
            self.best_sequence = validate_sequence(self.best_sequence)
            if len(self.best_sequence) != len(self.sequence):
                raise ValueError("best_sequence must have the same length as sequence")
            self.history.add(self.best_sequence)

    def clone(self) -> "PeptideOptimizationState":
        return PeptideOptimizationState(
            sequence=self.sequence,
            score_fn=self.score_fn,
            patience=self.patience,
            stop_on_decrease=self.stop_on_decrease,
            improvement_tolerance=self.improvement_tolerance,
            history=set(self.history),
            best_score=self.best_score,
            best_sequence=self.best_sequence,
            current_score=self.current_score,
            consecutive_no_improvement=self.consecutive_no_improvement,
            steps=self.steps,
            termination_reason=self.termination_reason,
        )

    def legal_actions(self) -> list[int]:
        if self.is_terminal():
            return []
        actions = legal_actions(self.sequence, self.history)
        if not actions:
            self.termination_reason = "no_legal_actions"
        return actions

    def is_terminal(self) -> bool:
        return self.termination_reason is not None

    def apply(self, action: int) -> StepResult:
        if self.is_terminal():
            raise RuntimeError(f"cannot apply an action after {self.termination_reason}")
        if isinstance(action, bool) or not isinstance(action, int):
            raise TypeError("action must be an integer; action 0 is valid")

        parent = self.sequence
        try:
            # Do not test action truthiness: zero encodes position 0 -> residue A.
            position, residue = decode_action(action, len(self.sequence), AMINO_ACIDS)
        except ValueError:
            self.termination_reason = "invalid_action"
            return StepResult(
                action=action,
                parent_sequence=parent,
                sequence=parent,
                score=float(self.current_score),
                improved=False,
                consecutive_no_improvement=self.consecutive_no_improvement,
                terminal=True,
                termination_reason=self.termination_reason,
            )
        if parent[position] == residue:
            self.termination_reason = "no_change"
            return StepResult(
                action=action,
                parent_sequence=parent,
                sequence=parent,
                score=float(self.current_score),
                improved=False,
                consecutive_no_improvement=self.consecutive_no_improvement,
                terminal=True,
                termination_reason=self.termination_reason,
            )
        candidate = apply_action(parent, action, AMINO_ACIDS)
        if candidate in self.history:
            self.termination_reason = "reversion_or_revisit"
            return StepResult(
                action=action,
                parent_sequence=parent,
                sequence=parent,
                score=float(self.current_score),
                improved=False,
                consecutive_no_improvement=self.consecutive_no_improvement,
                terminal=True,
                termination_reason=self.termination_reason,
            )
        if sum(a != b for a, b in zip(parent, candidate)) != 1:
            raise AssertionError("an action must change exactly one residue")

        previous_score = float(self.current_score)
        score = float(self.score_fn(candidate))
        improved = score > float(self.best_score) + self.improvement_tolerance

        self.sequence = candidate
        self.current_score = score
        self.history.add(candidate)
        self.steps += 1
        if improved:
            self.best_score = score
            self.best_sequence = candidate
            self.consecutive_no_improvement = 0
        else:
            self.consecutive_no_improvement += 1

        if self.stop_on_decrease and score < previous_score - self.improvement_tolerance:
            self.termination_reason = "fitness_decrease"
        elif self.consecutive_no_improvement >= self.patience:
            self.termination_reason = "no_improvement_patience"

        return StepResult(
            action=action,
            parent_sequence=parent,
            sequence=candidate,
            score=score,
            improved=improved,
            consecutive_no_improvement=self.consecutive_no_improvement,
            terminal=self.is_terminal(),
            termination_reason=self.termination_reason,
        )
