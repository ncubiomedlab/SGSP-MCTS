"""Exact architecture loader for the retained legacy batch-920 checkpoint.

This network is intentionally separate from :class:`PolicyValueNetwork`.
It reconstructs the tensor names and shapes in the recovered checkpoint so
the artifact can be inspected or used for legacy inference.  It must not be
described as the corrected manuscript-matching architecture.
"""

from __future__ import annotations

import re

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError("Install the 'training' optional dependency to load legacy checkpoints") from exc


class LegacyPolicyValueNetwork(nn.Module):
    def __init__(self, sequence_length: int = 24):
        super().__init__()
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        self.sequence_length = sequence_length
        self.conv1 = nn.Conv1d(20, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.act_conv1 = nn.Conv1d(128, 80, kernel_size=3, padding=1)
        setattr(
            self,
            f"act_final_{sequence_length}",
            nn.Linear(sequence_length * 80, sequence_length * 20),
        )
        self.val_conv1 = nn.Conv1d(128, 20, kernel_size=3, padding=1)
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        self.val_fc1 = nn.Linear(20, 128)
        self.val_fc2 = nn.Linear(128, 1)

    def forward(self, state):
        if state.ndim != 3 or state.shape[1:] != (20, self.sequence_length):
            raise ValueError(f"expected [batch,20,{self.sequence_length}] state tensor")
        shared = F.relu(self.conv1(state))
        shared = F.relu(self.conv2(shared))
        shared = F.relu(self.conv3(shared))
        policy_features = F.relu(self.act_conv1(shared)).transpose(1, 2).contiguous().flatten(1)
        policy_layer = getattr(self, f"act_final_{self.sequence_length}")
        log_policy = F.log_softmax(policy_layer(policy_features), dim=1)
        value_features = self.adaptive_pool(F.relu(self.val_conv1(shared))).squeeze(-1)
        value = torch.tanh(self.val_fc2(F.relu(self.val_fc1(value_features))))
        return log_policy, value.squeeze(1)


def load_legacy_checkpoint(path, *, sequence_length: int = 24, device: str = "cpu"):
    match = re.match(r"^(\d+)\.(\d+)", str(torch.__version__))
    if match is None or tuple(map(int, match.groups())) < (2, 10):
        raise RuntimeError(
            "legacy weight loading requires PyTorch 2.10 or later for the "
            "patched weights_only unpickler"
        )
    state_dict = torch.load(path, map_location=device, weights_only=True)
    model = LegacyPolicyValueNetwork(sequence_length).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model
