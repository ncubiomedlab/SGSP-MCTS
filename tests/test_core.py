from __future__ import annotations

import json
import hashlib
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path

import numpy as np

from sgsp_mcts.encoding import action_index, apply_action, legal_actions, one_hot
from sgsp_mcts.environment import PeptideOptimizationState
from sgsp_mcts.evaluators import StudyCandidateCsvEvaluator, scores_from_mapping
from sgsp_mcts.mcts import Node, PUCTSearch
from sgsp_mcts.ngram import NgramKLDivergence
from sgsp_mcts.provenance import verify_source_manifest
from sgsp_mcts.reward import RewardConfig, SurrogateScores, calculate_reward


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class CoreTests(unittest.TestCase):
    def test_one_hot_state(self):
        state = one_hot("AR")
        self.assertEqual(state.shape, (20, 2))
        np.testing.assert_allclose(state.sum(axis=0), [1.0, 1.0])

    def test_action_zero_is_legal(self):
        self.assertIn(0, legal_actions("R"))
        self.assertEqual(apply_action("R", 0), "A")
        state = PeptideOptimizationState("R", score_fn=lambda sequence: float(sequence == "A"))
        result = state.apply(0)
        self.assertEqual(result.sequence, "A")

    def test_single_site_change_and_no_revisit(self):
        state = PeptideOptimizationState("RR", score_fn=lambda seq: float(seq.count("A")), stop_on_decrease=False)
        result = state.apply(action_index(0, "A", 2))
        self.assertEqual(sum(a != b for a, b in zip(result.parent_sequence, result.sequence)), 1)
        result = state.apply(action_index(0, "R", 2))
        self.assertTrue(result.terminal)
        self.assertEqual(result.termination_reason, "reversion_or_revisit")
        self.assertEqual(result.sequence, "AR")

    def test_no_change_and_out_of_range_actions_terminate(self):
        no_change = PeptideOptimizationState("AR", score_fn=lambda _seq: 1.0)
        result = no_change.apply(action_index(0, "A", 2))
        self.assertTrue(result.terminal)
        self.assertEqual(result.termination_reason, "no_change")

        invalid = PeptideOptimizationState("AR", score_fn=lambda _seq: 1.0)
        result = invalid.apply(10_000)
        self.assertTrue(result.terminal)
        self.assertEqual(result.termination_reason, "invalid_action")

    def test_patience_is_exactly_ten_steps(self):
        state = PeptideOptimizationState("RR", score_fn=lambda _seq: 1.0, patience=10, stop_on_decrease=False)
        for step, residue in enumerate("ANDCQEGHIL", start=1):
            result = state.apply(action_index(0, residue, 2))
            self.assertEqual(result.terminal, step == 10)
        self.assertEqual(state.termination_reason, "no_improvement_patience")

    def test_best_sequence_survives_a_decreasing_terminal_mutation(self):
        scores = {"RR": 0.0, "AR": 2.0, "AA": 1.0}
        state = PeptideOptimizationState("RR", score_fn=scores.__getitem__)
        first = state.apply(action_index(0, "A", 2))
        self.assertFalse(first.terminal)
        second = state.apply(action_index(1, "A", 2))
        self.assertTrue(second.terminal)
        self.assertEqual(second.termination_reason, "fitness_decrease")
        self.assertEqual(state.sequence, "AA")
        self.assertEqual(state.best_sequence, "AR")
        self.assertEqual(state.best_score, 2.0)

    def test_mic_is_in_total_reward(self):
        scores = SurrogateScores(
            sequence="AAAA", mic={"Sa": 1.0, "Ec": 3.0}, plddt=50.0,
            amp_probability=0.5, hemolysis_score=0.25, kl_divergence=2.0,
        )
        config = RewardConfig(
            mic_weights={"Sa": 2.0, "Ec": 4.0}, plddt_weight=0.1,
            amp_weight=1.0, hemolysis_weight=2.0, kl_weight=0.5,
        )
        result = calculate_reward(scores, config)
        self.assertAlmostEqual(result.mic_component, 2.0)
        self.assertAlmostEqual(result.total_reward, 6.0)

    def test_bundled_ngram_scorer_is_deterministic(self):
        scorer = NgramKLDivergence.from_json(
            PACKAGE_ROOT / "data/derived/high_activity_ngram_distribution.json"
        )
        observed = scorer("FLPMLAGLAANFNPKIVCKITKKC")
        self.assertAlmostEqual(observed, 7.645034015334906, places=10)
        self.assertTrue(scorer.version.startswith("sha256:"))

    def test_study_candidate_table_adapter_maps_endpoints(self):
        evaluator = StudyCandidateCsvEvaluator(
            PACKAGE_ROOT / "data/study_subset/representative_candidate_evaluations.csv"
        )
        scores = evaluator.evaluate("FLPMLAGLAANFNPKIVCKITKKC")
        self.assertEqual(set(scores.mic), {"Sa", "Ec"})
        config = RewardConfig({"Sa": 7.5, "Ec": 7.5}, 0.03, 1.0, 2.0, 0.1)
        self.assertAlmostEqual(calculate_reward(scores, config).total_reward, 0.9485540319552426)

    def test_real_predictor_mapping_requires_mic_units(self):
        payload = {
            "sequence": "AAAA",
            "mic": {"Sa": 4.0},
            "plddt": 70.0,
            "amp_probability": 0.8,
            "hemolysis_score": 0.1,
            "kl_divergence": 1.0,
            "predictor_versions": {"all": "test"},
        }
        with self.assertRaisesRegex(ValueError, "mic_unit"):
            scores_from_mapping(payload, require_mic_unit=True)
        payload["mic_unit"] = "ug/mL"
        self.assertEqual(
            scores_from_mapping(payload, require_mic_unit=True).mic["Sa"],
            4.0,
        )

    def test_missing_weighted_mic_is_omitted_when_configured(self):
        scores = SurrogateScores(
            sequence="AAAA", mic={"Sa": 1.0}, plddt=50.0,
            amp_probability=0.5, hemolysis_score=0.25, kl_divergence=2.0,
        )
        config = RewardConfig(
            {"Sa": 1.0, "Ec": 1.0}, 0.1, 1.0, 2.0, 0.5,
            missing_mic_policy="omit",
        )
        result = calculate_reward(scores, config)
        self.assertAlmostEqual(result.mic_component, 0.5)

    def test_missing_weighted_mic_can_fail_closed(self):
        scores = SurrogateScores(
            sequence="AAAA", mic={"Sa": 1.0}, plddt=50.0,
            amp_probability=0.5, hemolysis_score=0.25, kl_divergence=2.0,
        )
        config = RewardConfig(
            {"Sa": 1.0, "Ec": 1.0}, 0.1, 1.0, 2.0, 0.5,
            missing_mic_policy="error",
        )
        with self.assertRaisesRegex(ValueError, "Ec"):
            calculate_reward(scores, config)

    def test_single_player_backup_keeps_sign(self):
        root = Node(prior=1.0)
        child = Node(prior=0.5, parent=root)
        leaf = Node(prior=0.5, parent=child)
        leaf.backup_single_player(0.75)
        for node in (root, child, leaf):
            self.assertAlmostEqual(node.q, 0.75)

    def test_complete_puct_run_with_uniform_policy(self):
        state = PeptideOptimizationState("RR", score_fn=lambda seq: float(seq.count("A")), stop_on_decrease=False)

        def policy_value(search_state):
            actions = search_state.legal_actions()
            return ({action: 1.0 for action in actions}, search_state.current_score)

        search = PUCTSearch(policy_value, c_puct=2.0, simulations=4)
        search.run(state)
        policy = search.visit_policy()
        self.assertTrue(policy)
        self.assertAlmostEqual(sum(policy.values()), 1.0)

    def test_visit_policy_is_stable_at_small_temperature(self):
        root = Node(prior=1.0)
        root.children = {
            0: Node(prior=0.5, parent=root, visits=100),
            1: Node(prior=0.5, parent=root, visits=1),
        }
        search = PUCTSearch(lambda _state: ({}, 0.0), simulations=1)
        search.root = root
        policy = search.visit_policy(temperature=0.001)
        self.assertTrue(all(np.isfinite(probability) for probability in policy.values()))
        self.assertAlmostEqual(sum(policy.values()), 1.0)
        self.assertGreater(policy[0], 0.999)

    def test_root_noise_normalizes_and_advance_reuses_subtree(self):
        root = Node(prior=1.0)
        root.children = {
            0: Node(prior=0.5, parent=root, visits=2),
            1: Node(prior=0.5, parent=root, visits=1),
        }
        root.mix_dirichlet_noise(0.3, 0.25, np.random.default_rng(7))
        self.assertAlmostEqual(sum(child.prior for child in root.children.values()), 1.0)
        self.assertNotAlmostEqual(root.children[0].prior, 0.5)
        search = PUCTSearch(lambda _state: ({}, 0.0), simulations=1)
        search.root = root
        expected = root.children[0]
        search.advance(0)
        self.assertIs(search.root, expected)
        self.assertIsNone(search.root.parent)

    def test_release_validator(self):
        completed = subprocess.run(
            [sys.executable, str(PACKAGE_ROOT / "scripts/validate_release.py")],
            text=True,
            capture_output=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertTrue(payload["automated_integrity_checks_pass"])
        self.assertTrue(payload["technical_github_structure_ready"])
        self.assertFalse(payload["corrected_run_artifacts_verifiable"])
        self.assertTrue(payload["public_release_approval_required"])

    def test_source_manifest_verifies_current_tree(self):
        observed = verify_source_manifest(PACKAGE_ROOT)
        self.assertEqual(len(observed), 64)

    def test_source_manifest_allows_a_separately_hashed_local_wrapper(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            tracked = root / "src/sgsp_mcts/tracked.py"
            tracked.parent.mkdir(parents=True)
            tracked.write_text("VALUE = 1\n", encoding="utf-8")
            digest = hashlib.sha256(tracked.read_bytes()).hexdigest()
            (root / "MANIFEST.sha256").write_text(
                f"{digest}  src/sgsp_mcts/tracked.py\n",
                encoding="utf-8",
            )
            (root / "predictor_wrapper.py").write_text(
                "# local integration\n",
                encoding="utf-8",
            )
            self.assertEqual(len(verify_source_manifest(root)), 64)
            (root / "src/sgsp_mcts/untracked.py").write_text(
                "VALUE = 2\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unmanifested_source"):
                verify_source_manifest(root)


if __name__ == "__main__":
    unittest.main()
