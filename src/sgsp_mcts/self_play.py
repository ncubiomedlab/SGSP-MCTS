"""Self-play collection using single-player PUCT and named surrogate scores."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np

try:
    import torch
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError("Install the 'training' optional dependency to collect self-play data") from exc

from .encoding import AMINO_ACIDS, one_hot
from .environment import PeptideOptimizationState
from .evaluators import Evaluator
from .mcts import PUCTSearch
from .network import PolicyValueNetwork
from .reward import RewardConfig, RewardResult, SurrogateScores, calculate_reward
from .training_data import TrainingExample, require_sha256, write_training_jsonl
from .value_transform import ValueTransform


@dataclass(frozen=True)
class SelfPlayConfig:
    simulations: int = 100
    c_puct: float = 5.0
    temperature: float = 1.0
    max_steps: int = 500
    patience: int = 10
    stop_on_decrease: bool = True
    seed: int = 70
    dirichlet_alpha: float = 0.3
    dirichlet_fraction: float = 0.25
    value_transform_mode: str = "tanh"
    value_center: float = 0.0
    value_scale: float = 1.0
    value_target_mode: str = "post_action"

    def validate(self) -> None:
        if self.simulations <= 0 or self.c_puct <= 0 or self.max_steps <= 0 or self.patience <= 0:
            raise ValueError("simulations, c_puct, max_steps, and patience must be positive")
        if self.temperature < 0 or self.seed < 0:
            raise ValueError("temperature and seed must be non-negative")
        if self.dirichlet_alpha <= 0 or not 0.0 <= self.dirichlet_fraction <= 1.0:
            raise ValueError("dirichlet_alpha must be positive and dirichlet_fraction in [0,1]")
        if self.value_target_mode not in {"post_action", "episode_final"}:
            raise ValueError("value_target_mode must be 'post_action' or 'episode_final'")
        self.value_transform().validate()

    def value_transform(self) -> ValueTransform:
        return ValueTransform(self.value_transform_mode, self.value_center, self.value_scale)


@dataclass(frozen=True)
class ObjectiveEvaluation:
    scores: SurrogateScores
    reward: RewardResult
    value_target: float


class SurrogateObjective:
    def __init__(
        self, evaluator: Evaluator, reward_config: RewardConfig, value_transform: ValueTransform
    ):
        reward_config.validate()
        value_transform.validate()
        self.evaluator = evaluator
        self.reward_config = reward_config
        self.value_transform = value_transform
        self.cache: dict[str, ObjectiveEvaluation] = {}
        self.predictor_versions: dict[str, str] | None = None

    def evaluate(self, sequence: str) -> ObjectiveEvaluation:
        if sequence not in self.cache:
            scores = self.evaluator.evaluate(sequence)
            if scores.sequence != sequence:
                raise ValueError("evaluator returned scores for a different sequence")
            if not scores.predictor_versions or any(
                not str(key).strip() or not str(value).strip()
                for key, value in scores.predictor_versions.items()
            ):
                raise ValueError("self-play evaluators must report non-empty predictor_versions")
            observed_versions = {
                str(key).strip(): str(value).strip()
                for key, value in scores.predictor_versions.items()
            }
            if self.predictor_versions is None:
                self.predictor_versions = observed_versions
            elif self.predictor_versions != observed_versions:
                raise ValueError(
                    "predictor_versions changed within one self-play collection run"
                )
            reward = calculate_reward(scores, self.reward_config)
            self.cache[sequence] = ObjectiveEvaluation(
                scores=scores,
                reward=reward,
                value_target=self.value_transform.forward(reward.total_reward),
            )
        return self.cache[sequence]

    def __call__(self, sequence: str) -> float:
        return self.evaluate(sequence).value_target


class SelfPlayCollector:
    def __init__(
        self,
        model: PolicyValueNetwork,
        evaluator: Evaluator,
        reward_config: RewardConfig,
        config: SelfPlayConfig,
        *,
        device: str = "cpu",
    ):
        config.validate()
        self.model = model
        self.evaluator = evaluator
        self.config = config
        self.value_transform = config.value_transform()
        self.objective = SurrogateObjective(evaluator, reward_config, self.value_transform)
        self.device = torch.device(device)
        self.model.to(self.device)
        self.rng = np.random.default_rng(config.seed)

    def _policy_value(self, state: PeptideOptimizationState) -> tuple[dict[int, float], float]:
        if state.is_terminal():
            return {}, float(state.current_score)
        legal = state.legal_actions()
        if not legal:
            return {}, float(state.current_score)
        encoded = torch.from_numpy(one_hot(state.sequence)).unsqueeze(0).to(self.device)
        self.model.eval()
        with torch.no_grad():
            log_policy, value = self.model(encoded)
        probabilities = torch.exp(log_policy[0]).detach().cpu().numpy()
        legal_probabilities = probabilities[legal]
        total = float(legal_probabilities.sum())
        if not np.isfinite(total) or total <= 0.0:
            legal_probabilities = np.full(len(legal), 1.0 / len(legal))
        else:
            legal_probabilities = legal_probabilities / total
        return dict(zip(legal, (float(item) for item in legal_probabilities))), float(value[0].detach().cpu())

    def collect_episode(
        self,
        start_sequence: str,
        *,
        run_id: str,
        episode: int,
        config_sha256: str,
        model_state_sha256: str,
    ) -> list[TrainingExample]:
        run_id = run_id.strip()
        if not run_id:
            raise ValueError("run_id must not be empty")
        if isinstance(episode, bool) or not isinstance(episode, int) or episode < 0:
            raise ValueError("episode must be a non-negative integer")
        config_sha256 = require_sha256(config_sha256, "config_sha256")
        model_state_sha256 = require_sha256(
            model_state_sha256, "model_state_sha256"
        )
        state = PeptideOptimizationState(
            sequence=start_sequence,
            score_fn=self.objective,
            patience=self.config.patience,
            stop_on_decrease=self.config.stop_on_decrease,
        )
        drafts: list[dict[str, object]] = []
        action_space_size = len(state.sequence) * len(AMINO_ACIDS)
        search = PUCTSearch(
            self._policy_value,
            c_puct=self.config.c_puct,
            simulations=self.config.simulations,
            dirichlet_alpha=self.config.dirichlet_alpha,
            dirichlet_fraction=self.config.dirichlet_fraction,
            rng=self.rng,
        )
        episode_end_reason: str | None = None
        for step in range(self.config.max_steps):
            pre_search_rng_state = json.dumps(
                self.rng.bit_generator.state, sort_keys=True, separators=(",", ":")
            )
            pre_search_rng_state_sha256 = hashlib.sha256(
                pre_search_rng_state.encode("utf-8")
            ).hexdigest()
            search.run(state)
            visit_policy = search.visit_policy(self.config.temperature)
            if not visit_policy:
                episode_end_reason = "no_visit_policy"
                break
            actions = np.fromiter(visit_policy.keys(), dtype=np.int64)
            probabilities = np.fromiter(visit_policy.values(), dtype=np.float64)
            rng_state = json.dumps(self.rng.bit_generator.state, sort_keys=True, separators=(",", ":"))
            rng_state_sha256 = hashlib.sha256(rng_state.encode("utf-8")).hexdigest()
            action = int(self.rng.choice(actions, p=probabilities / probabilities.sum()))
            parent_sequence = state.sequence
            dense_policy = np.zeros(action_space_size, dtype=np.float64)
            for candidate_action, probability in visit_policy.items():
                dense_policy[candidate_action] = probability
            result = state.apply(action)
            evaluation = self.objective.evaluate(result.sequence)
            if not np.isclose(result.score, evaluation.value_target, rtol=0.0, atol=1e-12):
                raise AssertionError("environment and recorded value target disagree")
            drafts.append({
                "sequence": parent_sequence,
                "target_policy": tuple(float(item) for item in dense_policy),
                "step": step,
                "rng_state_sha256": rng_state_sha256,
                "rng_state": json.loads(rng_state),
                "rng_state_before_search": json.loads(pre_search_rng_state),
                "rng_state_before_search_sha256": pre_search_rng_state_sha256,
                "selected_action": action,
                "post_action_sequence": result.sequence,
                "post_action_raw_reward": evaluation.reward.total_reward,
                "post_action_value": evaluation.value_target,
                "post_action_reward_components": {
                    "mic": evaluation.reward.mic_component,
                    "plddt": evaluation.reward.plddt_component,
                    "amp": evaluation.reward.amp_component,
                    "hemolysis": evaluation.reward.hemolysis_component,
                    "kl": evaluation.reward.kl_component,
                },
                "post_action_termination_reason": result.termination_reason,
                "post_action_evaluation": evaluation,
            })
            search.advance(action)
            if result.terminal:
                episode_end_reason = result.termination_reason
                break
        else:
            episode_end_reason = "max_steps"
        if not drafts:
            raise RuntimeError("self-play episode produced no training records")

        # The default follows the manuscript's post-mutation target timing and
        # applies the explicitly recorded value transform. A shared final-
        # episode outcome remains an explicitly labelled experimental mode.
        final_evaluation = self.objective.evaluate(state.sequence)
        if state.best_sequence is None:
            raise AssertionError("environment did not retain an episode-best sequence")
        best_evaluation = self.objective.evaluate(state.best_sequence)
        final_reward_components = {
            "mic": final_evaluation.reward.mic_component,
            "plddt": final_evaluation.reward.plddt_component,
            "amp": final_evaluation.reward.amp_component,
            "hemolysis": final_evaluation.reward.hemolysis_component,
            "kl": final_evaluation.reward.kl_component,
        }
        records: list[TrainingExample] = []
        for draft in drafts:
            if self.config.value_target_mode == "post_action":
                target_evaluation = draft["post_action_evaluation"]
                target_definition = "post_action_reward"
                value_target_definition = "tanh-normalized post-mutation surrogate reward"
            else:
                target_evaluation = final_evaluation
                target_definition = "episode_final_reward"
                value_target_definition = "tanh-normalized episode-final surrogate reward"
            if not isinstance(target_evaluation, ObjectiveEvaluation):
                raise AssertionError("missing objective evaluation in self-play draft")
            target_scores = {
                "mic": dict(target_evaluation.scores.mic),
                "plddt": target_evaluation.scores.plddt,
                "amp_probability": target_evaluation.scores.amp_probability,
                "hemolysis_score": target_evaluation.scores.hemolysis_score,
                "kl_divergence": target_evaluation.scores.kl_divergence,
            }
            records.append(TrainingExample(
                sequence=str(draft["sequence"]),
                target_policy=tuple(draft["target_policy"]),
                target_value=target_evaluation.value_target,
                target_definition=target_definition,
                raw_reward=target_evaluation.reward.total_reward,
                run_id=run_id,
                episode=episode,
                step=int(draft["step"]),
                seed=self.config.seed,
                rng_state_sha256=str(draft["rng_state_sha256"]),
                value_transform=self.value_transform.to_mapping(),
                config_sha256=config_sha256,
                model_state_sha256=model_state_sha256,
                surrogate_scores=target_scores,
                predictor_versions=dict(target_evaluation.scores.predictor_versions),
                metadata={
                    "selected_action": draft["selected_action"],
                    "rng_state_before_action": draft["rng_state"],
                    "rng_state_before_search": draft["rng_state_before_search"],
                    "rng_state_before_search_sha256": draft["rng_state_before_search_sha256"],
                    "post_action_sequence": draft["post_action_sequence"],
                    "post_action_raw_reward": draft["post_action_raw_reward"],
                    "post_action_value": draft["post_action_value"],
                    "post_action_reward_components": draft["post_action_reward_components"],
                    "post_action_termination_reason": draft["post_action_termination_reason"],
                    "episode_final_reward_components": final_reward_components,
                    "episode_final_raw_reward": final_evaluation.reward.total_reward,
                    "episode_final_value": final_evaluation.value_target,
                    "episode_best_sequence": state.best_sequence,
                    "episode_best_raw_reward": best_evaluation.reward.total_reward,
                    "episode_best_value": best_evaluation.value_target,
                    "state_timing": "pre_action_state",
                    "value_target_definition": value_target_definition,
                    "episode_final_sequence": state.sequence,
                    "episode_end_reason": episode_end_reason,
                },
            ))
        return records

    def collect_to_jsonl(
        self,
        start_sequences: Sequence[str],
        path: str | Path,
        *,
        run_id: str,
        config_sha256: str,
        model_state_sha256: str,
    ) -> int:
        records: list[TrainingExample] = []
        for episode, start_sequence in enumerate(start_sequences):
            records.extend(
                self.collect_episode(
                    start_sequence,
                    run_id=run_id,
                    episode=episode,
                    config_sha256=config_sha256,
                    model_state_sha256=model_state_sha256,
                )
            )
        return write_training_jsonl(records, path)
