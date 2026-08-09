from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


try:
    import torch
except ImportError:
    torch = None


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
TEST_HASH = "87482c949a38336ddc454f28b08916900f09a8bde884e2d638c8725a5c9d2f5b"


@unittest.skipUnless(torch is not None, "PyTorch optional dependency is not installed")
class TorchTrainingTests(unittest.TestCase):
    @staticmethod
    def _sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_network_training_and_checkpoint_roundtrip(self):
        from sgsp_mcts.network import PolicyValueNetwork
        from sgsp_mcts.training_data import load_training_jsonl
        from sgsp_mcts.trainer import PolicyValueTrainer, TrainerConfig

        examples = load_training_jsonl(
            PACKAGE_ROOT / "data/examples/policy_value_training_fixture.jsonl", expected_length=4
        )
        network = PolicyValueNetwork(4)
        log_policy, value = network(torch.zeros((2, 20, 4)))
        self.assertEqual(tuple(log_policy.shape), (2, 80))
        self.assertEqual(tuple(value.shape), (2,))

        trainer = PolicyValueTrainer(TrainerConfig(sequence_length=4, batch_size=2, epochs=1, seed=7))
        history = trainer.fit(examples)
        self.assertEqual(len(history), 1)
        last = history[-1]
        self.assertAlmostEqual(
            last["loss"],
            last["policy_loss"] + last["value_loss"] + last["l2_loss"],
            places=5,
        )
        with TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "checkpoint.pt"
            trainer.save_checkpoint(
                checkpoint,
                training_data_path=PACKAGE_ROOT / "data/examples/policy_value_training_fixture.jsonl",
                run_id="unit-test",
                config_sha256=TEST_HASH,
            )
            restored = PolicyValueTrainer.from_checkpoint(
                checkpoint, device="cpu", trust_checkpoint=True
            )
            for expected, observed in zip(trainer.model.parameters(), restored.model.parameters()):
                self.assertTrue(torch.equal(expected.cpu(), observed.cpu()))
            self.assertEqual(restored.run_id, "unit-test")
            self.assertEqual(restored.config_sha256, TEST_HASH)
            trainer.fit(examples, epochs=1)
            restored.fit(examples, epochs=1)
            for expected, observed in zip(trainer.model.parameters(), restored.model.parameters()):
                self.assertTrue(torch.equal(expected.cpu(), observed.cpu()))

    def test_self_play_runs_puct_and_emits_policy_targets(self):
        from sgsp_mcts.evaluators import DeterministicSmokeEvaluator
        from sgsp_mcts.network import PolicyValueNetwork
        from sgsp_mcts.reward import RewardConfig
        from sgsp_mcts.self_play import SelfPlayCollector, SelfPlayConfig

        collector = SelfPlayCollector(
            PolicyValueNetwork(4),
            DeterministicSmokeEvaluator(),
            RewardConfig({"Sa": 1.0, "Ec": 1.0}, 0.01, 1.0, 1.0, 0.1),
            SelfPlayConfig(simulations=3, max_steps=2, patience=2, stop_on_decrease=False, seed=7),
        )
        records = collector.collect_episode(
            "RRRR",
            run_id="unit-test",
            episode=0,
            config_sha256=TEST_HASH,
            model_state_sha256=TEST_HASH,
        )
        self.assertGreaterEqual(len(records), 1)
        self.assertAlmostEqual(sum(records[0].target_policy), 1.0)
        self.assertTrue(all(record.target_definition == "post_action_reward" for record in records))
        self.assertTrue(all(record.target_value == record.metadata["post_action_value"] for record in records))

    def test_iterative_driver_resumes_latest_transaction(self):
        from sgsp_mcts.training_data import load_training_jsonl

        with TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "loop"
            common = [
                sys.executable,
                str(PACKAGE_ROOT / "scripts/run_training_loop.py"),
                "--start-sequence", "RRRR",
                "--self-play-config", str(PACKAGE_ROOT / "configs/self_play_smoke.json"),
                "--reward-config", str(PACKAGE_ROOT / "configs/reward_smoke.json"),
                "--trainer-config", str(PACKAGE_ROOT / "configs/trainer_smoke.json"),
                "--output-dir", str(output_dir),
                "--run-id", "resume-smoke",
                "--iterations", "1",
                "--synthetic-smoke",
            ]
            subprocess.run(common, check=True, capture_output=True, text=True)
            first_manifest = json.loads(
                (output_dir / "run_manifest.json").read_text(encoding="utf-8")
            )
            first_replay = output_dir / first_manifest["training_data_path"]
            first_checkpoint = output_dir / first_manifest["checkpoint_path"]
            first_replay_hash = self._sha256(first_replay)
            first_checkpoint_hash = self._sha256(first_checkpoint)
            first_examples = load_training_jsonl(first_replay, expected_length=4)

            subprocess.run(
                [
                    *common,
                    "--resume", str(first_checkpoint),
                    "--trust-checkpoint",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            second_manifest = json.loads(
                (output_dir / "run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                [item["iteration"] for item in second_manifest["iterations"]],
                [1, 2],
            )
            self.assertEqual(self._sha256(first_replay), first_replay_hash)
            self.assertEqual(self._sha256(first_checkpoint), first_checkpoint_hash)
            latest_replay = output_dir / second_manifest["training_data_path"]
            latest_checkpoint = output_dir / second_manifest["checkpoint_path"]
            self.assertEqual(self._sha256(latest_replay), second_manifest["training_data_sha256"])
            self.assertEqual(self._sha256(latest_checkpoint), second_manifest["checkpoint_sha256"])
            latest_examples = load_training_jsonl(latest_replay, expected_length=4)
            self.assertGreater(len(latest_examples), len(first_examples))
            self.assertEqual(
                latest_examples[len(first_examples)].sequence,
                first_manifest["iterations"][-1]["restart_sequences"][0],
            )
            self.assertNotEqual(
                first_manifest["collector_rng_state"],
                second_manifest["collector_rng_state"],
            )


if __name__ == "__main__":
    unittest.main()
