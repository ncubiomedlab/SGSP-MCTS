"""Policy-value network matching the architecture stated in the manuscript."""

from __future__ import annotations

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError("Install the training extra (`pip install -e '.[training]'`) to use PolicyValueNetwork") from exc


class PolicyValueNetwork(nn.Module):
    def __init__(self, sequence_length: int, alphabet_size: int = 20):
        super().__init__()
        if sequence_length <= 0 or alphabet_size != 20:
            raise ValueError("SGSP-MCTS requires a positive length and 20 standard amino acids")
        self.sequence_length = sequence_length
        self.alphabet_size = alphabet_size
        self.trunk = nn.Sequential(
            nn.Conv1d(20, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.policy_conv1 = nn.Conv1d(128, 80, kernel_size=3, padding=1)
        self.policy_conv2 = nn.Conv1d(80, 20, kernel_size=3, padding=1)
        self.policy_dense = nn.Linear(20 * sequence_length, 20 * sequence_length)
        self.value_dense1 = nn.Linear(128 * sequence_length, 128)
        self.value_dense2 = nn.Linear(128, 1)

    def forward(self, state):
        if state.ndim != 3 or state.shape[1:] != (20, self.sequence_length):
            raise ValueError(f"expected [batch,20,{self.sequence_length}] state tensor")
        shared = self.trunk(state)
        policy = F.relu(self.policy_conv1(shared))
        policy = F.relu(self.policy_conv2(policy)).flatten(1)
        log_policy = F.log_softmax(self.policy_dense(policy), dim=1)
        value = torch.tanh(self.value_dense2(F.relu(self.value_dense1(shared.flatten(1)))))
        return log_policy, value.squeeze(1)


def alpha_zero_loss(
    log_policy,
    value,
    target_policy,
    target_value,
    *,
    parameters=None,
    l2_coefficient: float = 0.0,
):
    """Return value MSE, policy cross-entropy, and optional manuscript L2 term."""
    if l2_coefficient < 0:
        raise ValueError("l2_coefficient must be non-negative")
    if log_policy.ndim != 2 or target_policy.shape != log_policy.shape:
        raise ValueError("target_policy must have the same [batch, actions] shape as log_policy")
    if value.ndim != 1 or target_value.shape != value.shape:
        raise ValueError("target_value must have the same [batch] shape as value")
    tensors = {
        "log_policy": log_policy,
        "value": value,
        "target_policy": target_policy,
        "target_value": target_value,
    }
    for name, tensor in tensors.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} contains non-finite values")
    if torch.any(target_policy < 0):
        raise ValueError("target_policy contains negative probabilities")
    if not torch.allclose(
        target_policy.sum(dim=1),
        torch.ones(target_policy.shape[0], device=target_policy.device, dtype=target_policy.dtype),
        rtol=0.0,
        atol=1e-5,
    ):
        raise ValueError("each target_policy row must sum to one")
    value_loss = F.mse_loss(value, target_value)
    policy_loss = -(target_policy * log_policy).sum(dim=1).mean()
    if l2_coefficient:
        if parameters is None:
            raise ValueError("parameters are required when l2_coefficient is non-zero")
        l2_penalty = sum(parameter.square().sum() for parameter in parameters)
    else:
        l2_penalty = value.new_zeros(())
    return value_loss + policy_loss + l2_coefficient * l2_penalty
