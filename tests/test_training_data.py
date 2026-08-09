from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from sgsp_mcts.training_data import load_training_jsonl, stack_examples, write_training_jsonl


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = PACKAGE_ROOT / "data/examples/policy_value_training_fixture.jsonl"
TEST_HASH = "87482c949a38336ddc454f28b08916900f09a8bde884e2d638c8725a5c9d2f5b"


class TrainingDataTests(unittest.TestCase):
    def test_fixture_shapes_and_policy_normalization(self):
        examples = load_training_jsonl(FIXTURE, expected_length=4)
        states, policies, values = stack_examples(examples)
        self.assertEqual(states.shape, (3, 20, 4))
        self.assertEqual(policies.shape, (3, 80))
        self.assertEqual(values.shape, (3,))
        np.testing.assert_allclose(policies.sum(axis=1), np.ones(3))

    def test_incomplete_policy_is_rejected(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.jsonl"
            payload = {
                "schema_version": "1.2", "run_id": "bad", "episode": 0,
                "step": 0, "seed": 0, "sequence": "RRRR",
                "target_policy": {"0": 0.8}, "target_value": 0.0,
                "target_definition": "post_action_reward",
                "rng_state_sha256": TEST_HASH, "value_transform": {"mode": "tanh", "center": 0, "scale": 1},
                "raw_reward": 0.0, "surrogate_scores": {}, "predictor_versions": {},
                "config_sha256": TEST_HASH, "model_state_sha256": TEST_HASH,
            }
            path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sum to 1"):
                load_training_jsonl(path, expected_length=4)

    def test_no_op_policy_action_is_rejected(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad_noop.jsonl"
            payload = {
                "schema_version": "1.2", "run_id": "bad", "episode": 0,
                "step": 0, "seed": 0, "sequence": "ARRR",
                "target_policy": {"0": 1.0}, "target_value": 0.0,
                "target_definition": "post_action_reward",
                "rng_state_sha256": TEST_HASH, "value_transform": {"mode": "tanh", "center": 0, "scale": 1},
                "raw_reward": 0.0, "surrogate_scores": {}, "predictor_versions": {},
                "config_sha256": TEST_HASH, "model_state_sha256": TEST_HASH,
            }
            path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no-op"):
                load_training_jsonl(path, expected_length=4)

    def test_unbounded_value_target_is_rejected(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad_value.jsonl"
            payload = {
                "schema_version": "1.2", "run_id": "bad", "episode": 0,
                "step": 0, "seed": 0, "rng_state_sha256": TEST_HASH, "sequence": "RRRR",
                "target_policy": {"0": 1.0}, "target_value": 2.0,
                "target_definition": "post_action_reward",
                "value_transform": {"mode": "tanh", "center": 0, "scale": 1},
                "raw_reward": 2.0, "surrogate_scores": {}, "predictor_versions": {},
                "config_sha256": TEST_HASH, "model_state_sha256": TEST_HASH,
            }
            path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inside"):
                load_training_jsonl(path, expected_length=4)

    def test_target_must_match_transformed_raw_reward(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad_transform.jsonl"
            payload = {
                "schema_version": "1.2", "run_id": "bad", "episode": 0,
                "step": 0, "seed": 0, "rng_state_sha256": TEST_HASH, "sequence": "RRRR",
                "target_policy": {"0": 1.0}, "target_value": 0.0,
                "target_definition": "post_action_reward", "raw_reward": 2.0,
                "value_transform": {"mode": "tanh", "center": 0, "scale": 1},
                "surrogate_scores": {}, "predictor_versions": {},
                "config_sha256": TEST_HASH, "model_state_sha256": TEST_HASH,
            }
            path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_training_jsonl(path, expected_length=4)

    def test_sha256_identifiers_are_strict(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad_hash.jsonl"
            payload = {
                "schema_version": "1.2", "run_id": "bad", "episode": 0,
                "step": 0, "seed": 0, "rng_state_sha256": "not-a-hash", "sequence": "RRRR",
                "target_policy": {"0": 1.0}, "target_value": 0.0,
                "target_definition": "post_action_reward", "raw_reward": 0.0,
                "value_transform": {"mode": "tanh", "center": 0, "scale": 1},
                "surrogate_scores": {"source": "synthetic"},
                "predictor_versions": {"all": "synthetic"},
                "config_sha256": TEST_HASH, "model_state_sha256": TEST_HASH,
            }
            path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "64 hexadecimal"):
                load_training_jsonl(path, expected_length=4)

    def test_episode_outcome_must_be_shared(self):
        rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
        rows[1]["raw_reward"] = 0.6
        rows[1]["target_value"] = float(np.tanh(0.6 / 5.0))
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "inconsistent_episode.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "inconsistent outcome"):
                load_training_jsonl(path, expected_length=4)

    def test_post_action_targets_may_vary_within_episode(self):
        rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
        for index, row in enumerate(rows):
            row["target_definition"] = "post_action_reward"
            row["raw_reward"] = 0.5 + 0.1 * index
            row["target_value"] = float(np.tanh(row["raw_reward"] / 5.0))
            selected_action = index * 20
            post_action_sequence = list(row["sequence"])
            post_action_sequence[index] = "A"
            row["metadata"].update({
                "selected_action": selected_action,
                "post_action_sequence": "".join(post_action_sequence),
                "post_action_raw_reward": row["raw_reward"],
                "post_action_value": row["target_value"],
            })
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "post_action.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            examples = load_training_jsonl(path, expected_length=4)
        self.assertEqual([item.target_definition for item in examples], ["post_action_reward"] * 3)
        self.assertEqual(len({item.raw_reward for item in examples}), 3)

    def test_post_action_metadata_must_match_the_labeled_transition(self):
        row = json.loads(FIXTURE.read_text(encoding="utf-8").splitlines()[0])
        row["target_definition"] = "post_action_reward"
        row["metadata"].update({
            "selected_action": 0,
            "post_action_sequence": "ARRR",
            "post_action_raw_reward": row["raw_reward"],
            "post_action_value": row["target_value"],
        })
        row["metadata"]["post_action_sequence"] = "AARR"
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad_post_action.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not equal applying"):
                load_training_jsonl(path, expected_length=4)

    def test_embedded_rng_state_must_match_hash(self):
        row = json.loads(FIXTURE.read_text(encoding="utf-8").splitlines()[0])
        row["metadata"]["rng_state_before_action"] = {"synthetic": 0}
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad_rng.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_training_jsonl(path, expected_length=4)

    def test_one_run_cannot_mix_predictor_versions(self):
        rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
        rows[1]["predictor_versions"] = {"all": "DIFFERENT"}
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "mixed_predictors.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "mixes configuration, predictor"):
                load_training_jsonl(path, expected_length=4)

    def test_one_run_cannot_mix_target_definitions_between_episodes(self):
        rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
        rows[2]["episode"] = 1
        rows[2]["step"] = 0
        rows[2]["target_definition"] = "post_action_reward"
        rows[2]["metadata"].update({
            "selected_action": 40,
            "post_action_sequence": "AAAR",
            "post_action_raw_reward": rows[2]["raw_reward"],
            "post_action_value": rows[2]["target_value"],
        })
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "mixed_targets.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "mixes configuration"):
                load_training_jsonl(path, expected_length=4)

    def test_loader_rejects_mixed_value_transforms_within_one_run(self):
        rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
        rows[2]["episode"] = 1
        rows[2]["step"] = 0
        rows[2]["value_transform"] = {"mode": "tanh", "center": 1.0, "scale": 5.0}
        rows[2]["target_value"] = float(np.tanh((rows[2]["raw_reward"] - 1.0) / 5.0))
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "mixed_transforms.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "mixes configuration"):
                load_training_jsonl(path, expected_length=4)

    def test_writer_serializes_the_validated_normalized_record(self):
        example = load_training_jsonl(FIXTURE, expected_length=4)[0]
        modified = replace(example, sequence="rrrr", run_id="  synthetic-smoke  ")
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "normalized.jsonl"
            write_training_jsonl([modified], path)
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["sequence"], "RRRR")
        self.assertEqual(payload["run_id"], "synthetic-smoke")


if __name__ == "__main__":
    unittest.main()
