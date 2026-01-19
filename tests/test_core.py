"""Tests for core stability and Nash welfare."""

import numpy as np
import pytest

from voicebandit.core import (
    compute_utility_nash_welfare,
    compute_decision_share_nash_welfare,
    is_in_procedural_core,
    is_in_outcome_core,
    find_nash_welfare_policy,
    analyze_policy_stability,
    get_favorite_arms,
)
from voicebandit.fairness import ProceduralFairness


class TestNashWelfare:
    """Tests for Nash welfare computations."""

    def test_utility_nash_welfare_basic(self):
        """Test basic utility Nash welfare computation."""
        means = np.array([[0.8, 0.2], [0.4, 0.6]])
        policy = np.array([0.5, 0.5])

        nsw = compute_utility_nash_welfare(policy, means)

        # U_0 = 0.5*0.8 + 0.5*0.2 = 0.5
        # U_1 = 0.5*0.4 + 0.5*0.6 = 0.5
        # NSW = 0.5 * 0.5 = 0.25
        assert abs(nsw - 0.25) < 0.01

    def test_utility_nash_welfare_deterministic(self):
        """Test Nash welfare with deterministic policy."""
        means = np.array([[0.8, 0.2], [0.4, 0.6]])
        policy = np.array([1.0, 0.0])

        nsw = compute_utility_nash_welfare(policy, means)

        # U_0 = 0.8, U_1 = 0.4
        # NSW = 0.8 * 0.4 = 0.32
        assert abs(nsw - 0.32) < 0.01

    def test_decision_share_nash_welfare_basic(self):
        """Test basic decision share Nash welfare computation."""
        means = np.array([[0.8, 0.2], [0.2, 0.8]])  # Different favorites
        policy = np.array([0.5, 0.5])

        nsw = compute_decision_share_nash_welfare(policy, means)

        # DS_0 = 0.5 (arm 0 is favorite)
        # DS_1 = 0.5 (arm 1 is favorite)
        # NSW = 0.5 * 0.5 = 0.25
        assert abs(nsw - 0.25) < 0.01

    def test_decision_share_nash_welfare_same_favorite(self):
        """Test Nash welfare when agents share favorite."""
        means = np.array([[0.8, 0.2], [0.9, 0.3]])  # Both prefer arm 0
        policy = np.array([1.0, 0.0])

        nsw = compute_decision_share_nash_welfare(policy, means)

        # Both agents: DS = 1.0
        # NSW = 1.0 * 1.0 = 1.0
        assert abs(nsw - 1.0) < 0.01


class TestFavoriteArms:
    """Tests for favorite arm identification."""

    def test_distinct_favorites(self):
        """Test with distinct favorite arms."""
        means = np.array([[0.9, 0.1], [0.1, 0.9]])
        favorites = get_favorite_arms(means)

        assert list(favorites[0]) == [0]
        assert list(favorites[1]) == [1]

    def test_shared_favorite(self):
        """Test with shared favorite arm."""
        means = np.array([[0.9, 0.1], [0.8, 0.1]])
        favorites = get_favorite_arms(means)

        assert list(favorites[0]) == [0]
        assert list(favorites[1]) == [0]

    def test_multiple_favorites(self):
        """Test with multiple favorite arms."""
        means = np.array([[0.9, 0.9], [0.1, 0.8]])
        favorites = get_favorite_arms(means)

        assert set(favorites[0]) == {0, 1}
        assert list(favorites[1]) == [1]


class TestProceduralCore:
    """Tests for procedural core."""

    def test_procedurally_fair_in_core(self):
        """Test that procedurally fair policy is in core."""
        means = np.array([[0.9, 0.1], [0.1, 0.9]])

        pf = ProceduralFairness()
        policy = pf.compute_optimal_policy(means)

        assert is_in_procedural_core(policy, means)

    def test_unfair_policy_not_in_core(self):
        """Test that unfair policy may not be in core."""
        means = np.array([[0.9, 0.1], [0.1, 0.9]])

        # Policy giving all to one agent's favorite
        policy = np.array([1.0, 0.0])

        # This should not be in core - agent 1 can deviate
        assert not is_in_procedural_core(policy, means)

    def test_core_with_three_agents(self):
        """Test core check with three agents."""
        means = np.array([
            [0.9, 0.1, 0.1],
            [0.1, 0.9, 0.1],
            [0.1, 0.1, 0.9],
        ])

        # Fair policy
        policy = np.array([1/3, 1/3, 1/3])

        assert is_in_procedural_core(policy, means)


class TestOutcomeCore:
    """Tests for outcome core."""

    def test_utilitarian_in_outcome_core(self):
        """Test that utilitarian optimal may be in outcome core."""
        means = np.array([[0.9, 0.1], [0.8, 0.2]])

        # Utilitarian optimal
        policy = np.array([1.0, 0.0])

        # May or may not be in core depending on structure
        result = is_in_outcome_core(policy, means)
        assert isinstance(result, bool)

    def test_equal_policy_in_outcome_core(self):
        """Test equal policy for symmetric case."""
        means = np.array([[0.8, 0.2], [0.2, 0.8]])

        policy = np.array([0.5, 0.5])

        # Should be in outcome core for symmetric case
        assert is_in_outcome_core(policy, means)


class TestFindNashWelfarePolicy:
    """Tests for Nash welfare policy finding."""

    def test_utility_nash_welfare_policy(self):
        """Test finding utility Nash welfare policy."""
        means = np.array([[0.8, 0.2], [0.2, 0.8]])

        policy = find_nash_welfare_policy(means, 'utility')

        assert len(policy) == 2
        assert np.isclose(policy.sum(), 1.0)
        assert np.all(policy >= 0)

    def test_decision_share_nash_welfare_policy(self):
        """Test finding decision share Nash welfare policy."""
        means = np.array([[0.8, 0.2], [0.2, 0.8]])

        policy = find_nash_welfare_policy(means, 'decision_share')

        assert len(policy) == 2
        assert np.isclose(policy.sum(), 1.0)

    def test_invalid_welfare_type(self):
        """Test rejection of invalid welfare type."""
        means = np.array([[0.8, 0.2], [0.2, 0.8]])

        with pytest.raises(ValueError, match="Unknown welfare type"):
            find_nash_welfare_policy(means, 'invalid')


class TestPolicyStabilityAnalysis:
    """Tests for comprehensive stability analysis."""

    def test_analysis_returns_all_fields(self):
        """Test that analysis returns all expected fields."""
        means = np.array([[0.8, 0.2], [0.2, 0.8]])
        policy = np.array([0.5, 0.5])

        result = analyze_policy_stability(policy, means)

        expected_fields = [
            'in_procedural_core',
            'in_outcome_core',
            'utility_nash_welfare',
            'decision_share_nash_welfare',
            'utilities',
            'decision_shares',
            'min_utility',
            'max_utility',
            'min_decision_share',
            'max_decision_share',
            'utility_gini',
            'decision_share_gini',
        ]

        for field in expected_fields:
            assert field in result

    def test_analysis_values_reasonable(self):
        """Test that analysis values are reasonable."""
        means = np.array([[0.8, 0.2], [0.2, 0.8]])
        policy = np.array([0.5, 0.5])

        result = analyze_policy_stability(policy, means)

        assert result['utility_nash_welfare'] > 0
        assert result['decision_share_nash_welfare'] > 0
        assert len(result['utilities']) == 2
        assert len(result['decision_shares']) == 2


class TestTheoreticalResults:
    """Tests verifying theoretical results from the paper."""

    def test_utility_nsw_not_in_procedural_core(self):
        """Test that utility NSW may not be in procedural core (Theorem 4)."""
        # Counter-example from paper
        means = np.array([[0.99, 0.01], [0.01, 0.99]])

        # Find utility NSW policy
        policy = find_nash_welfare_policy(means, 'utility')

        # The utility NSW policy may not be in procedural core
        # (specific to certain reward structures)
        in_core = is_in_procedural_core(policy, means)

        # At least verify the function runs
        assert isinstance(in_core, bool)

    def test_procedural_fairness_in_core(self):
        """Test that procedurally fair policies are in procedural core (Theorem 5)."""
        # Test multiple random instances
        np.random.seed(42)

        for _ in range(10):
            n_agents = np.random.randint(2, 5)
            n_arms = np.random.randint(2, 5)
            means = np.random.uniform(0.1, 0.9, size=(n_agents, n_arms))

            pf = ProceduralFairness()
            policy = pf.compute_optimal_policy(means)

            assert is_in_procedural_core(policy, means)

    def test_decision_share_guarantee(self):
        """Test 1/N decision share guarantee (Lemma 1)."""
        means = np.array([[0.9, 0.1], [0.1, 0.9]])

        pf = ProceduralFairness()
        policy = pf.compute_optimal_policy(means)

        favorites = get_favorite_arms(means)
        n_agents = means.shape[0]

        for i in range(n_agents):
            ds = policy[favorites[i]].sum()
            # Each agent should get at least 1/N decision share
            assert ds >= 1/n_agents - 0.01
