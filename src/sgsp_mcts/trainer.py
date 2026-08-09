"""Deterministic policy--value training and checkpointing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
import tempfile
from typing import Any, Sequence

import numpy as np

try:
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError("Install the 'training' optional dependency to train SGSP-MCTS") from exc

from .encoding import AMINO_ACIDS
from .network import PolicyValueNetwork, alpha_zero_loss
from .training_data import TrainingExample, require_sha256, sha256_file, stack_examples


CHECKPOINT_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class TrainerConfig:
    sequence_length: int
    learning_rate: float = 2e-3
    batch_size: int = 32
    epochs: int = 5
    l2_coefficient: float = 1e-4
    gradient_clip_norm: float | None = 5.0
    seed: int = 70
    device: str = "auto"
    deterministic_algorithms: bool = True

    def validate(self) -> None:
        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        if self.learning_rate <= 0 or self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("learning_rate, batch_size, and epochs must be positive")
        if self.l2_coefficient < 0:
            raise ValueError("l2_coefficient must be non-negative")
        if self.gradient_clip_norm is not None and self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive when supplied")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")


def trainer_config_from_json(path: str | Path) -> TrainerConfig:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    fields = set(TrainerConfig.__dataclass_fields__)
    unknown = set(payload) - fields - {"status"}
    if unknown:
        raise ValueError("unknown trainer configuration fields: " + ", ".join(sorted(unknown)))
    config = TrainerConfig(**{key: value for key, value in payload.items() if key in fields})
    config.validate()
    return config


def resolve_device(requested: str) -> "torch.device":
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def seed_everything(seed: int, deterministic_algorithms: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_algorithms:
        torch.use_deterministic_algorithms(True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True


def model_state_sha256(model: "torch.nn.Module") -> str:
    """Hash a model's named tensor values without serializing a pickle container."""
    import hashlib

    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


class PolicyValueTrainer:
    def __init__(self, config: TrainerConfig):
        config.validate()
        self.config = config
        self.device = resolve_device(config.device)
        seed_everything(config.seed, config.deterministic_algorithms)
        self.model = PolicyValueNetwork(config.sequence_length).to(self.device)
        # L2 is kept explicit in alpha_zero_loss to match the manuscript loss.
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate, weight_decay=0.0)
        self.completed_epochs = 0
        self.history: list[dict[str, float | int]] = []
        self.value_transform: dict[str, Any] | None = None
        self.run_id: str | None = None
        self.config_sha256: str | None = None
        self.training_data_sha256: str | None = None
        self.training_data_sha256_history: list[str] = []

    def fit(self, examples: Sequence[TrainingExample], *, epochs: int | None = None) -> list[dict[str, float | int]]:
        states, policies, values = stack_examples(examples)
        if states.shape[2] != self.config.sequence_length:
            raise ValueError("training sequences do not match configured sequence_length")
        dataset = TensorDataset(
            torch.from_numpy(states), torch.from_numpy(policies), torch.from_numpy(values)
        )
        value_transform = dict(examples[0].value_transform)
        if self.value_transform is not None and self.value_transform != value_transform:
            raise ValueError("value transform differs from the transform used by earlier epochs")
        self.value_transform = value_transform
        epochs_to_run = self.config.epochs if epochs is None else int(epochs)
        if epochs_to_run <= 0:
            raise ValueError("epochs must be positive")

        for _ in range(epochs_to_run):
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.config.seed + self.completed_epochs + 1)
            loader = DataLoader(
                dataset,
                batch_size=min(self.config.batch_size, len(dataset)),
                shuffle=True,
                generator=generator,
                drop_last=False,
            )
            self.model.train()
            sums = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "l2_loss": 0.0}
            observations = 0
            for state_batch, policy_batch, value_batch in loader:
                state_batch = state_batch.to(self.device)
                policy_batch = policy_batch.to(self.device)
                value_batch = value_batch.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                log_policy, value = self.model(state_batch)
                loss = alpha_zero_loss(
                    log_policy,
                    value,
                    policy_batch,
                    value_batch,
                    parameters=self.model.parameters(),
                    l2_coefficient=self.config.l2_coefficient,
                )
                with torch.no_grad():
                    policy_loss = -(policy_batch * log_policy).sum(dim=1).mean()
                    value_loss = F.mse_loss(value, value_batch)
                    l2_penalty = sum(
                        parameter.detach().square().sum() for parameter in self.model.parameters()
                    )
                loss.backward()
                if self.config.gradient_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip_norm)
                self.optimizer.step()

                batch_size = state_batch.shape[0]
                observations += batch_size
                sums["loss"] += float(loss.detach().cpu()) * batch_size
                sums["policy_loss"] += float(policy_loss.detach().cpu()) * batch_size
                sums["value_loss"] += float(value_loss.detach().cpu()) * batch_size
                sums["l2_loss"] += float(self.config.l2_coefficient * l2_penalty.detach().cpu()) * batch_size

            self.completed_epochs += 1
            record: dict[str, float | int] = {
                "epoch": self.completed_epochs,
                "examples": observations,
                **{name: total / observations for name, total in sums.items()},
            }
            self.history.append(record)
        return list(self.history)

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        training_data_path: str | Path,
        run_id: str,
        config_sha256: str,
        allow_training_data_update: bool = False,
    ) -> Path:
        run_id = run_id.strip()
        if not run_id:
            raise ValueError("run_id must not be empty")
        config_sha256 = require_sha256(config_sha256, "config_sha256")
        training_data_sha256 = sha256_file(training_data_path)
        if self.run_id is not None and self.run_id != run_id:
            raise ValueError("run_id differs from the resumed checkpoint")
        if self.config_sha256 is not None and self.config_sha256 != config_sha256:
            raise ValueError("configuration checksum differs from the resumed checkpoint")
        if (
            self.training_data_sha256 is not None
            and self.training_data_sha256 != training_data_sha256
            and not allow_training_data_update
        ):
            raise ValueError("training-data checksum differs from the resumed checkpoint")
        self.run_id = run_id
        self.config_sha256 = config_sha256
        self.training_data_sha256 = training_data_sha256
        if not self.training_data_sha256_history or self.training_data_sha256_history[-1] != training_data_sha256:
            self.training_data_sha256_history.append(training_data_sha256)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "model_class": "PolicyValueNetwork",
            "architecture": "manuscript_1d_cnn_32_64_128_policy_80_20_value_128",
            "sequence_length": self.config.sequence_length,
            "alphabet": AMINO_ACIDS,
            "run_id": run_id,
            "completed_epochs": self.completed_epochs,
            "trainer_config": asdict(self.config),
            "config_sha256": config_sha256,
            "training_data_sha256": training_data_sha256,
            "training_data_sha256_history": list(self.training_data_sha256_history),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "history": list(self.history),
            "value_transform": dict(self.value_transform or {}),
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
        }
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary_path = Path(handle.name)
            torch.save(payload, temporary_path)
            with temporary_path.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
        return path

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: str = "auto",
        trust_checkpoint: bool = False,
    ) -> "PolicyValueTrainer":
        # Full trainer checkpoints contain Python/NumPy RNG states and therefore
        # require pickle deserialization. Never load an untrusted checkpoint.
        if not trust_checkpoint:
            raise ValueError(
                "refusing to deserialize a full trainer checkpoint without trust_checkpoint=True"
            )
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError("unsupported checkpoint schema")
        require_sha256(payload.get("config_sha256", ""), "checkpoint config_sha256")
        require_sha256(payload.get("training_data_sha256", ""), "training_data_sha256")
        config_payload = dict(payload["trainer_config"])
        config_payload["device"] = device
        trainer = cls(TrainerConfig(**config_payload))
        trainer.model.load_state_dict(payload["model_state_dict"], strict=True)
        trainer.optimizer.load_state_dict(payload["optimizer_state_dict"])
        for optimizer_state in trainer.optimizer.state.values():
            for key, value in optimizer_state.items():
                if torch.is_tensor(value):
                    optimizer_state[key] = value.to(trainer.device)
        trainer.completed_epochs = int(payload["completed_epochs"])
        trainer.history = list(payload.get("history", []))
        trainer.value_transform = dict(payload.get("value_transform", {})) or None
        trainer.run_id = str(payload["run_id"])
        trainer.config_sha256 = str(payload["config_sha256"])
        trainer.training_data_sha256 = str(payload["training_data_sha256"])
        trainer.training_data_sha256_history = [
            require_sha256(item, "training_data_sha256_history item")
            for item in payload.get(
                "training_data_sha256_history", [trainer.training_data_sha256]
            )
        ]
        random.setstate(payload["python_random_state"])
        np.random.set_state(payload["numpy_random_state"])
        torch.set_rng_state(payload["torch_rng_state"])
        if trainer.device.type == "cuda" and payload.get("cuda_rng_state_all"):
            torch.cuda.set_rng_state_all(payload["cuda_rng_state_all"])
        trainer.model.to(trainer.device)
        return trainer
