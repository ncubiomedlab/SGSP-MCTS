"""SGSP-MCTS reference training and sequence-search core."""

__version__ = "0.4.0"

from .encoding import AMINO_ACIDS, decode_action, one_hot, validate_sequence
from .environment import PeptideOptimizationState, StepResult
from .ngram import NgramKLDivergence
from .reward import RewardConfig, RewardResult, SurrogateScores, calculate_reward
from .training_data import TrainingExample, load_training_jsonl
from .value_transform import ValueTransform

__all__ = [
    "AMINO_ACIDS",
    "__version__",
    "PeptideOptimizationState",
    "NgramKLDivergence",
    "RewardConfig",
    "RewardResult",
    "SurrogateScores",
    "StepResult",
    "TrainingExample",
    "ValueTransform",
    "calculate_reward",
    "decode_action",
    "load_training_jsonl",
    "one_hot",
    "validate_sequence",
]
