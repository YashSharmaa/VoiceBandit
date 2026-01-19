"""Tests for the multi-agent multi-armed bandit framework."""

import numpy as np
import pytest

from voicebandit.bandits import RewardStructure, Policy, MultiAgentBandit


class TestRewardStructure:
    """Tests for RewardStructure class."""

    def test_basic_creation(self):
        """Test basic reward structure creation."""
        means = np.array([[0.5, 0.3], [0.4, 0.6]])
        rs = RewardStructure(means)

        assert rs.n_agents == 2
        assert rs.n_arms == 2
        np.testing.assert_array_equal(rs.means, means)

    def test_invalid_means_not_2d(self):
        """Test rejection of non-2D means."""
        with pytest.raises(ValueError, match="2D array"):
            RewardStructure(np.array([0.5, 0.3]))

    def test_invalid_means_out_of_bounds(self):
        """Test rejection of means outside (0, 1)."""
        with pytest.raises(ValueError, match="strictly in"):
            RewardStructure(np.array([[0.0, 0.5], [0.5, 0.5]]))

        with pytest.raises(ValueError, match="strictly in"):
            RewardStructure(np.array([[1.0, 0.5], [0.5, 0.5]]))

    def test_sample_shape(self):
        """Test that sampling returns correct shape."""
        means = np.array([[0.5, 0.3], [0.4, 0.6]])
        rs = RewardStructure(means)

        rewards = rs.sample(0)
        assert rewards.shape == (2,)
        assert np.all((rewards >= 0) & (rewards <= 1))

    def test_get_favorite_arms(self):
        """Test favorite arm identification."""
        means = np.array([[0.8, 0.3], [0.4, 0.7]])
        rs = RewardStructure(means)

        assert list(rs.get_favorite_arms(0)) == [0]
        assert list(rs.get_favorite_arms(1)) == [1]

    def test_multiple_favorite_arms(self):
        """Test when agent has multiple favorite arms."""
        means = np.array([[0.8, 0.8], [0.4, 0.7]])
        rs = RewardStructure(means)

        # Both arms are favorites for agent 0
        favs = rs.get_favorite_arms(0)
        assert len(favs) == 2
        assert set(favs) == {0, 1}

    def test_from_preferences(self):
        """Test creation from preference orderings."""
        preferences = [[0, 1, 2], [2, 0, 1]]
        rs = RewardStructure.from_preferences(preferences)

        assert rs.n_agents == 2
        assert rs.n_arms == 3
        # First choice should have highest mean
        assert rs.means[0, 0] > rs.means[0, 1] > rs.means[0, 2]
        assert rs.means[1, 2] > rs.means[1, 0] > rs.means[1, 1]

    def test_random_generation(self):
        """Test random reward structure generation."""
        rs = RewardStructure.random(3, 4, seed=42)

        assert rs.n_agents == 3
        assert rs.n_arms == 4
        assert np.all((rs.means > 0) & (rs.means < 1))


class TestPolicy:
    """Tests for Policy class."""

    def test_basic_creation(self):
        """Test basic policy creation."""
        p = Policy(np.array([0.5, 0.3, 0.2]))
        assert p.n_arms == 3
        np.testing.assert_array_almost_equal(p.probabilities, [0.5, 0.3, 0.2])

    def test_invalid_not_sum_to_one(self):
        """Test rejection of probabilities not summing to 1."""
        with pytest.raises(ValueError, match="sum to 1"):
            Policy(np.array([0.5, 0.3, 0.1]))

    def test_invalid_negative(self):
        """Test rejection of negative probabilities."""
        with pytest.raises(ValueError, match="non-negative"):
            Policy(np.array([0.5, 0.6, -0.1]))

    def test_uniform(self):
        """Test uniform policy creation."""
        p = Policy.uniform(5)
        np.testing.assert_array_almost_equal(p.probabilities, [0.2] * 5)

    def test_deterministic(self):
        """Test deterministic policy creation."""
        p = Policy.deterministic(2, 4)
        np.testing.assert_array_almost_equal(p.probabilities, [0, 0, 1, 0])

    def test_sample_arm(self):
        """Test arm sampling."""
        p = Policy.deterministic(1, 3)
        for _ in range(10):
            assert p.sample_arm() == 1


class TestMultiAgentBandit:
    """Tests for MultiAgentBandit class."""

    @pytest.fixture
    def simple_bandit(self):
        """Create a simple bandit for testing."""
        means = np.array([[0.8, 0.3], [0.4, 0.7]])
        rs = RewardStructure(means)
        return MultiAgentBandit(rs)

    def test_initialization(self, simple_bandit):
        """Test bandit initialization."""
        assert simple_bandit.n_agents == 2
        assert simple_bandit.n_arms == 2
        assert simple_bandit.t == 0
        np.testing.assert_array_equal(simple_bandit.arm_counts, [0, 0])

    def test_pull_updates_state(self, simple_bandit):
        """Test that pulling arms updates state correctly."""
        simple_bandit.pull(0)

        assert simple_bandit.t == 1
        assert simple_bandit.arm_counts[0] == 1
        assert simple_bandit.arm_counts[1] == 0
        assert simple_bandit.estimates[0, 0] > 0 or simple_bandit.estimates[0, 0] == 0

    def test_pull_multiple(self, simple_bandit):
        """Test multiple pulls."""
        for _ in range(5):
            simple_bandit.pull(0)
        for _ in range(3):
            simple_bandit.pull(1)

        assert simple_bandit.t == 8
        assert simple_bandit.arm_counts[0] == 5
        assert simple_bandit.arm_counts[1] == 3

    def test_reset(self, simple_bandit):
        """Test reset functionality."""
        simple_bandit.pull(0)
        simple_bandit.pull(1)
        simple_bandit.reset()

        assert simple_bandit.t == 0
        np.testing.assert_array_equal(simple_bandit.arm_counts, [0, 0])
        np.testing.assert_array_equal(simple_bandit.estimates, np.zeros((2, 2)))

    def test_compute_utility(self, simple_bandit):
        """Test utility computation."""
        policy = np.array([0.5, 0.5])
        utilities = simple_bandit.compute_utility(policy)

        # U_0 = 0.5 * 0.8 + 0.5 * 0.3 = 0.55
        # U_1 = 0.5 * 0.4 + 0.5 * 0.7 = 0.55
        np.testing.assert_array_almost_equal(utilities, [0.55, 0.55])

    def test_compute_decision_share(self, simple_bandit):
        """Test decision share computation."""
        policy = np.array([0.6, 0.4])
        ds = simple_bandit.compute_decision_share(policy)

        # Agent 0's favorite is arm 0 -> DS = 0.6
        # Agent 1's favorite is arm 1 -> DS = 0.4
        np.testing.assert_array_almost_equal(ds, [0.6, 0.4])

    def test_confidence_radius_decreases(self, simple_bandit):
        """Test that confidence radius decreases with more pulls."""
        simple_bandit.pull(0)
        r1 = simple_bandit.get_confidence_radius(0)

        for _ in range(10):
            simple_bandit.pull(0)
        r2 = simple_bandit.get_confidence_radius(0)

        assert r2 < r1

    def test_estimated_favorites_converge(self):
        """Test that estimated favorites converge to true favorites."""
        means = np.array([[0.9, 0.1], [0.2, 0.8]])
        rs = RewardStructure(means, std=0.05)
        bandit = MultiAgentBandit(rs)

        # Pull arms many times
        for _ in range(100):
            bandit.pull(0)
            bandit.pull(1)

        # Should identify correct favorites with high confidence
        est_fav_0 = bandit.get_estimated_favorite_arms(0)
        est_fav_1 = bandit.get_estimated_favorite_arms(1)

        assert 0 in est_fav_0
        assert 1 in est_fav_1

    def test_reward_history(self, simple_bandit):
        """Test reward history tracking."""
        simple_bandit.pull(0)
        simple_bandit.pull(1)
        simple_bandit.pull(0)

        arms, rewards = simple_bandit.get_reward_history()

        assert arms == [0, 1, 0]
        assert rewards.shape == (3, 2)
