"""Device-independent single-player PUCT search."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt
from typing import Callable, Protocol

import numpy as np


class SearchState(Protocol):
    def clone(self) -> "SearchState": ...
    def legal_actions(self) -> list[int]: ...
    def apply(self, action: int) -> None: ...
    def is_terminal(self) -> bool: ...


PolicyValueFn = Callable[[SearchState], tuple[dict[int, float], float]]


@dataclass
class Node:
    prior: float
    parent: "Node | None" = None
    visits: int = 0
    value_sum: float = 0.0
    children: dict[int, "Node"] = field(default_factory=dict)

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0

    def select(self, c_puct: float) -> tuple[int, "Node"]:
        if not self.children:
            raise ValueError("cannot select from a leaf")
        parent_visits = max(1, self.visits)
        return max(
            self.children.items(),
            key=lambda item: item[1].q
            + c_puct * item[1].prior * sqrt(parent_visits) / (1 + item[1].visits),
        )

    def expand(self, priors: dict[int, float]) -> None:
        positive = {int(a): float(p) for a, p in priors.items() if float(p) > 0.0}
        total = sum(positive.values())
        if total <= 0.0:
            return
        for action, prior in positive.items():
            if action not in self.children:
                self.children[action] = Node(prior=prior / total, parent=self)

    def backup_single_player(self, value: float) -> None:
        """Back up the same objective value to every ancestor."""
        node: Node | None = self
        while node is not None:
            node.visits += 1
            node.value_sum += float(value)
            node = node.parent

    def mix_dirichlet_noise(
        self, alpha: float, fraction: float, rng: np.random.Generator
    ) -> None:
        if not self.children or alpha <= 0.0 or not 0.0 <= fraction <= 1.0:
            raise ValueError("root noise requires children, alpha > 0, and fraction in [0,1]")
        actions = list(self.children)
        noise = rng.dirichlet(np.full(len(actions), alpha, dtype=float))
        for action, noise_probability in zip(actions, noise):
            child = self.children[action]
            child.prior = (1.0 - fraction) * child.prior + fraction * float(noise_probability)


class PUCTSearch:
    def __init__(
        self,
        policy_value_fn: PolicyValueFn,
        c_puct: float = 5.0,
        simulations: int = 100,
        *,
        dirichlet_alpha: float | None = None,
        dirichlet_fraction: float = 0.0,
        rng: np.random.Generator | None = None,
    ):
        if c_puct <= 0 or simulations <= 0:
            raise ValueError("c_puct and simulations must be positive")
        if dirichlet_alpha is not None and dirichlet_alpha <= 0:
            raise ValueError("dirichlet_alpha must be positive when supplied")
        if not 0.0 <= dirichlet_fraction <= 1.0:
            raise ValueError("dirichlet_fraction must be in [0,1]")
        if dirichlet_fraction and dirichlet_alpha is None:
            raise ValueError("dirichlet_alpha is required when root noise is enabled")
        self.policy_value_fn = policy_value_fn
        self.c_puct = c_puct
        self.simulations = simulations
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_fraction = dirichlet_fraction
        self.rng = rng if rng is not None else np.random.default_rng()
        self.root = Node(prior=1.0)

    def run(self, root_state: SearchState) -> Node:
        noise_applied = False
        if self.root.children and self.dirichlet_fraction:
            self.root.mix_dirichlet_noise(
                float(self.dirichlet_alpha), self.dirichlet_fraction, self.rng
            )
            noise_applied = True
        for _ in range(self.simulations):
            state = root_state.clone()
            node = self.root
            while node.children and not state.is_terminal():
                action, node = node.select(self.c_puct)
                state.apply(action)
            priors, value = self.policy_value_fn(state)
            if not state.is_terminal():
                legal = set(state.legal_actions())
                node.expand({a: p for a, p in priors.items() if a in legal})
                if node is self.root and self.dirichlet_fraction and not noise_applied:
                    self.root.mix_dirichlet_noise(
                        float(self.dirichlet_alpha), self.dirichlet_fraction, self.rng
                    )
                    noise_applied = True
            node.backup_single_player(value)
        return self.root

    def visit_policy(self, temperature: float = 1.0) -> dict[int, float]:
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not self.root.children:
            return {}
        actions = list(self.root.children)
        visits = np.array([self.root.children[a].visits for a in actions], dtype=float)
        if temperature == 0:
            probs = np.zeros_like(visits)
            probs[int(np.argmax(visits))] = 1.0
        else:
            logits = np.log(np.maximum(visits, 1e-12)) / temperature
            logits -= np.max(logits)
            scaled = np.exp(logits)
            probs = scaled / scaled.sum()
        return {action: float(prob) for action, prob in zip(actions, probs)}

    def advance(self, action: int) -> None:
        child = self.root.children.get(action)
        self.root = child if child is not None else Node(prior=1.0)
        self.root.parent = None
