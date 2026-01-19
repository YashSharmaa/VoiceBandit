"""Tests for fairness objectives and scoring."""

import numpy as np
import pytest

from voicebandit.fairness import (
    ProceduralFairness,
    EqualityFairness,
    UtilitarianFairness,
    FairnessScorer,
)


class TestProceduralFairness:
    """Tests for ProceduralFairness class."""

    def test_optimal_policy_equal_favorites(self):
        """Test optimal policy when agents have different favorites."""
        # Agent 0 prefers arm 0, Agent 1 prefers arm 1
        means = np.array([[0.9, 0.1], [0.1, 0.9]])
        pf = ProceduralFairness()

        policy = pf.compute_optimal_policy(means)

        # Each agent should get 1/2 probability on their favorite
        np.testing.assert_array_almost_equal(policy, [0.5, 0.5], decimal=2)

    def test_optimal_policy_same_favorite(self):
        """Test optimal policy when agents share the same favorite."""
        # Both agents prefer arm 0
        means = np.array([[0.9, 0.1], [0.8, 0.1]])
        pf = ProceduralFairness()

        policy = pf.compute_optimal_policy(means)

        # All probability should go to arm 0
        assert policy[0] > 0.99

    def test_optimal_policy_three_agents(self):
        """Test with three agents having different preferences."""
        means = np.array([
            [0.9, 0.5, 0.1],  # Agent 0 prefers arm 0
            [0.1, 0.9, 0.5],  # Agent 1 prefers arm 1
            [0.1, 0.5, 0.9],  # Agent 2 prefers arm 2
        ])
        pf = ProceduralFairness()

        policy = pf.compute_optimal_policy(means)

        # Each agent should get ~1/3 on their favorite
        assert abs(policy[0] - 1/3) < 0.1
        assert abs(policy[1] - 1/3) < 0.1
        assert abs(policy[2] - 1/3) < 0.1

    def test_score_perfect(self):
        """Test scoring of perfectly procedurally fair policy."""
        means = np.array([[0.9, 0.1], [0.1, 0.9]])
        pf = ProceduralFairness()

        policy = np.array([0.5, 0.5])
        score = pf.score(policy, means)

        assert score > 0.99

    def test_score_imperfect(self):
        """Test scoring of imperfect policy."""
        means = np.array([[0.9, 0.1], [0.1, 0.9]])
        pf = ProceduralFairness()

        # Policy favoring agent 0
        policy = np.array([0.8, 0.2])
        score = pf.score(policy, means)

        # Should be less than perfect
        assert score < 1.0
        assert score > 0.5  # But still reasonable


class TestEqualityFairness:
    """Tests for EqualityFairness class."""

    def test_optimal_policy_symmetric(self):
        """Test optimal policy for symmetric rewards."""
        means = np.array([[0.8, 0.2], [0.2, 0.8]])
        ef = EqualityFairness()

        policy = ef.compute_optimal_policy(means)

        # Equal policy should minimize disparity
        np.testing.assert_array_almost_equal(policy, [0.5, 0.5], decimal=2)

    def test_optimal_policy_asymmetric(self):
        """Test optimal policy for asymmetric rewards."""
        means = np.array([[0.9, 0.1], [0.3, 0.7]])
        ef = EqualityFairness()

        policy = ef.compute_optimal_policy(means)

        # Should find a balance
        assert 0 < policy[0] < 1
        assert 0 < policy[1] < 1

    def test_score_perfect_equality(self):
        """Test scoring when utilities are equal."""
        means = np.array([[0.5, 0.5], [0.5, 0.5]])
        ef = EqualityFairness()

        policy = np.array([0.5, 0.5])
        score = ef.score(policy, means)

        assert score > 0.99

    def test_score_imperfect_equality(self):
        """Test scoring with unequal utilities."""
        means = np.array([[0.9, 0.1], [0.1, 0.9]])
        ef = EqualityFairness()

        # Optimal is [0.5, 0.5], try something else
        policy = np.array([1.0, 0.0])
        score = ef.score(policy, means)

        # Should be lower than optimal
        assert score < 0.99


class TestUtilitarianFairness:
    """Tests for UtilitarianFairness class."""

    def test_optimal_policy_single_best(self):
        """Test optimal policy when one arm is clearly best."""
        means = np.array([[0.9, 0.1], [0.8, 0.2]])
        uf = UtilitarianFairness()

        policy = uf.compute_optimal_policy(means)

        # Should put all probability on arm 0 (sum = 1.7 vs 0.3)
        np.testing.assert_array_almost_equal(policy, [1.0, 0.0])

    def test_optimal_policy_tie(self):
        """Test optimal policy when arms have equal total utility."""
        means = np.array([[0.8, 0.2], [0.2, 0.8]])
        uf = UtilitarianFairness()

        policy = uf.compute_optimal_policy(means)

        # Both arms have sum = 1.0, should pick one
        assert policy[0] == 1.0 or policy[1] == 1.0

    def test_score_optimal(self):
        """Test scoring of optimal utilitarian policy."""
        means = np.array([[0.9, 0.1], [0.8, 0.2]])
        uf = UtilitarianFairness()

        optimal = uf.compute_optimal_policy(means)
        score = uf.score(optimal, means)

        assert score > 0.99

    def test_score_suboptimal(self):
        """Test scoring of suboptimal policy."""
        means = np.array([[0.9, 0.1], [0.8, 0.2]])
        uf = UtilitarianFairness()

        # Suboptimal policy
        policy = np.array([0.0, 1.0])
        score = uf.score(policy, means)

        # Sum of means for arm 1 = 0.3, for arm 0 = 1.7
        expected = 0.3 / 1.7
        assert abs(score - expected) < 0.01


class TestFairnessScorer:
    """Tests for FairnessScorer class."""

    @pytest.fixture
    def scorer(self):
        """Create scorer with test means."""
        means = np.array([[0.8, 0.3], [0.4, 0.7]])
        return FairnessScorer(means)

    def test_score_returns_all_metrics(self, scorer):
        """Test that score returns all three metrics."""
        policy = np.array([0.5, 0.5])
        scores = scorer.score(policy)

        assert 'procedural' in scores
        assert 'equality' in scores
        assert 'utilitarian' in scores

    def test_scores_in_range(self, scorer):
        """Test that all scores are in [0, 1]."""
        policy = np.array([0.5, 0.5])
        scores = scorer.score(policy)

        for value in scores.values():
            assert 0 <= value <= 1

    def test_optimal_policies_cached(self, scorer):
        """Test that optimal policies are computed once and cached."""
        _ = scorer.get_optimal_policy('procedural')
        _ = scorer.get_optimal_policy('procedural')

        # Should be same object (cached)
        assert 'procedural' in scorer._optimal_policies

    def test_score_all_optimal(self, scorer):
        """Test scoring all optimal policies."""
        results = scorer.score_all_optimal_policies()

        assert len(results) == 3
        for policy_type in ['procedural', 'equality', 'utilitarian']:
            assert policy_type in results
            assert results[policy_type][policy_type] > 0.99  # Should score 1.0 on own metric


class TestFairnessTradeoffs:
    """Tests demonstrating impossibility results and tradeoffs."""

    def test_procedural_vs_equality_conflict(self):
        """Test that procedural and equality fairness can conflict."""
        # High disparity: agent 0 has very different rewards from agent 1
        means = np.array([[0.9, 0.1], [0.1, 0.9]])

        pf = ProceduralFairness()
        ef = EqualityFairness()

        pf_policy = pf.compute_optimal_policy(means)
        ef_policy = ef.compute_optimal_policy(means)

        # Both should be close in this symmetric case
        np.testing.assert_array_almost_equal(pf_policy, ef_policy, decimal=1)

        # Now test asymmetric case from paper
        means_asym = np.array([[0.9, 0.1], [0.1, 0.1]])

        pf_policy_asym = pf.compute_optimal_policy(means_asym)
        ef_policy_asym = ef.compute_optimal_policy(means_asym)

        # Procedural: should give 1/2 to arm 0 (both agents' favorite)
        # Equality: should balance utilities differently
        assert not np.allclose(pf_policy_asym, ef_policy_asym, atol=0.1)

    def test_procedural_vs_utilitarian_conflict(self):
        """Test that procedural and utilitarian fairness can conflict."""
        # Agent 0 prefers arm 0, Agent 1 prefers arm 1
        # But arm 0 has higher total utility
        means = np.array([[0.9, 0.3], [0.8, 0.85]])  # A0: arm0, A1: arm1

        pf = ProceduralFairness()
        uf = UtilitarianFairness()

        pf_policy = pf.compute_optimal_policy(means)
        uf_policy = uf.compute_optimal_policy(means)

        # Utilitarian should put all on arm 0 (sum 1.7 vs 1.15)
        assert uf_policy[0] > 0.99

        # Procedural should split since agents have different favorites
        assert pf_policy[0] < 1.0
        assert pf_policy[1] > 0.0
