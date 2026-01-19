"""Tests for learning algorithms."""

import numpy as np
import pytest

from voicebandit.bandits import RewardStructure, MultiAgentBandit
from voicebandit.algorithms import (
    LearnPolicy,
    ProceduralFairnessOptimizer,
    EqualityFairnessOptimizer,
    UtilitarianFairnessOptimizer,
)
from voicebandit.fairness import FairnessScorer


class TestProceduralFairnessOptimizer:
    """Tests for ProceduralFairnessOptimizer."""

    def test_gamma_validation(self):
        """Test gamma parameter validation."""
        with pytest.raises(ValueError, match="must be in"):
            ProceduralFairnessOptimizer(gamma=0)

        with pytest.raises(ValueError, match="must be in"):
            ProceduralFairnessOptimizer(gamma=1)

    def test_optimize_returns_valid_policy(self):
        """Test that optimizer returns valid policy."""
        opt = ProceduralFairnessOptimizer(gamma=0.7)

        estimates = np.array([[0.8, 0.3], [0.4, 0.7]])
        arm_counts = np.array([10, 10])

        policy = opt.optimize(estimates, arm_counts, t=100, alpha=1.0)

        assert len(policy) == 2
        assert np.isclose(policy.sum(), 1.0)
        assert np.all(policy >= 0)


class TestEqualityFairnessOptimizer:
    """Tests for EqualityFairnessOptimizer."""

    def test_optimize_returns_valid_policy(self):
        """Test that optimizer returns valid policy."""
        opt = EqualityFairnessOptimizer()

        estimates = np.array([[0.8, 0.3], [0.4, 0.7]])
        arm_counts = np.array([10, 10])

        policy = opt.optimize(estimates, arm_counts, t=100, alpha=4.0)

        assert len(policy) == 2
        assert np.isclose(policy.sum(), 1.0)
        assert np.all(policy >= 0)


class TestUtilitarianFairnessOptimizer:
    """Tests for UtilitarianFairnessOptimizer."""

    def test_optimize_returns_valid_policy(self):
        """Test that optimizer returns valid policy."""
        opt = UtilitarianFairnessOptimizer()

        estimates = np.array([[0.8, 0.3], [0.4, 0.7]])
        arm_counts = np.array([10, 10])

        policy = opt.optimize(estimates, arm_counts, t=100, alpha=2.0)

        assert len(policy) == 2
        assert np.isclose(policy.sum(), 1.0)
        assert np.all(policy >= 0)


class TestLearnPolicy:
    """Tests for LearnPolicy class."""

    @pytest.fixture
    def simple_bandit(self):
        """Create a simple bandit for testing."""
        means = np.array([[0.8, 0.3], [0.4, 0.7]])
        rs = RewardStructure(means, std=0.05)
        return MultiAgentBandit(rs)

    def test_invalid_fairness_type(self, simple_bandit):
        """Test rejection of invalid fairness type."""
        with pytest.raises(ValueError, match="Unknown fairness type"):
            LearnPolicy(simple_bandit, 'invalid')

    def test_procedural_learning(self, simple_bandit):
        """Test procedural fairness learning."""
        learner = LearnPolicy(simple_bandit, 'procedural')
        result = learner.run(T=500, track_scores=False)

        assert result.final_policy is not None
        assert len(result.final_policy) == 2
        assert np.isclose(result.final_policy.sum(), 1.0)

    def test_equality_learning(self, simple_bandit):
        """Test equality fairness learning."""
        learner = LearnPolicy(simple_bandit, 'equality', alpha=4.0)
        result = learner.run(T=500, track_scores=False)

        assert result.final_policy is not None
        assert len(result.final_policy) == 2

    def test_utilitarian_learning(self, simple_bandit):
        """Test utilitarian fairness learning."""
        learner = LearnPolicy(simple_bandit, 'utilitarian', alpha=2.0)
        result = learner.run(T=500, track_scores=False)

        assert result.final_policy is not None
        assert len(result.final_policy) == 2

    def test_learning_with_score_tracking(self, simple_bandit):
        """Test that score tracking works."""
        learner = LearnPolicy(simple_bandit, 'procedural')
        result = learner.run(T=500, track_scores=True, score_interval=100)

        assert len(result.score_history['procedural']) > 0
        assert len(result.score_history['equality']) > 0
        assert len(result.score_history['utilitarian']) > 0

    def test_arm_counts_updated(self, simple_bandit):
        """Test that arm counts are properly updated."""
        learner = LearnPolicy(simple_bandit, 'procedural')
        result = learner.run(T=100, track_scores=False)

        # All arms should have been pulled at least once (initialization)
        assert all(count > 0 for count in result.arm_counts)
        # Total pulls should equal T
        assert sum(result.arm_counts) == 100


class TestLearningConvergence:
    """Tests for learning algorithm convergence."""

    def test_procedural_convergence(self):
        """Test that procedural learning converges to fair policy."""
        # Simple case: each agent has distinct favorite
        means = np.array([[0.9, 0.1], [0.1, 0.9]])
        rs = RewardStructure(means, std=0.05)
        bandit = MultiAgentBandit(rs)

        learner = LearnPolicy(bandit, 'procedural')
        result = learner.run(T=2000, track_scores=False)

        # Should converge to approximately [0.5, 0.5]
        assert abs(result.final_policy[0] - 0.5) < 0.15
        assert abs(result.final_policy[1] - 0.5) < 0.15

    def test_utilitarian_convergence(self):
        """Test that utilitarian learning finds best arm."""
        means = np.array([[0.9, 0.3], [0.8, 0.2]])
        rs = RewardStructure(means, std=0.05)
        bandit = MultiAgentBandit(rs)

        learner = LearnPolicy(bandit, 'utilitarian', alpha=2.0)
        result = learner.run(T=2000, track_scores=False)

        # Should converge to arm 0 (total 1.7 vs 0.5)
        assert result.final_policy[0] > 0.8

    def test_learning_across_different_sizes(self):
        """Test learning with different numbers of agents/arms."""
        for n_agents in [2, 3, 5]:
            for n_arms in [2, 3, 5]:
                rs = RewardStructure.random(n_agents, n_arms, seed=42)
                bandit = MultiAgentBandit(rs)

                learner = LearnPolicy(bandit, 'procedural')
                result = learner.run(T=500, track_scores=False)

                assert len(result.final_policy) == n_arms
                assert np.isclose(result.final_policy.sum(), 1.0)
