"""
Multi-Agent Multi-Armed Bandit Framework.

Implements the core bandit structure where each arm pull generates
rewards for all agents from potentially different distributions.

Author: Yash Sharma (connnect@yashsharma.ai)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray


@dataclass
class RewardStructure:
    """
    Defines the reward structure for a multi-agent multi-armed bandit.

    Each entry mu[i, k] represents the mean reward agent i receives when arm k is pulled.
    Rewards are sampled from Beta distributions bounded in [0, 1].

    Attributes:
        means: N x K matrix of true reward means, where N is agents and K is arms.
        std: Standard deviation for reward sampling (default 0.1).
    """

    means: NDArray[np.floating]
    std: float = 0.1
    _alpha: NDArray[np.floating] = field(init=False, repr=False)
    _beta: NDArray[np.floating] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.means = np.asarray(self.means, dtype=np.float64)
        if self.means.ndim != 2:
            raise ValueError("Reward means must be a 2D array (N agents x K arms)")
        if not np.all((self.means > 0) & (self.means < 1)):
            raise ValueError("All reward means must be strictly in (0, 1)")

        # Compute Beta distribution parameters from mean and std
        # For Beta(a, b): mean = a/(a+b), var = ab/((a+b)^2(a+b+1))
        self._alpha, self._beta = self._compute_beta_params(self.means, self.std)

    @staticmethod
    def _compute_beta_params(
        mean: NDArray[np.floating],
        std: float
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """Compute Beta distribution parameters from mean and std."""
        var = std ** 2
        # Ensure variance is valid for Beta distribution
        max_var = mean * (1 - mean)
        var = np.minimum(var, max_var * 0.99)  # Keep variance feasible

        common = mean * (1 - mean) / var - 1
        alpha = mean * common
        beta = (1 - mean) * common
        return np.maximum(alpha, 0.1), np.maximum(beta, 0.1)

    @property
    def n_agents(self) -> int:
        return self.means.shape[0]

    @property
    def n_arms(self) -> int:
        return self.means.shape[1]

    def sample(self, arm: int) -> NDArray[np.floating]:
        """Sample rewards for all agents when pulling the specified arm."""
        return np.random.beta(self._alpha[:, arm], self._beta[:, arm])

    def get_favorite_arms(self, agent: int) -> NDArray[np.intp]:
        """Get the set of favorite arms for an agent (arms with maximum mean)."""
        max_mean = np.max(self.means[agent])
        return np.where(np.isclose(self.means[agent], max_mean))[0]

    def get_all_favorite_arms(self) -> list[NDArray[np.intp]]:
        """Get favorite arms for all agents."""
        return [self.get_favorite_arms(i) for i in range(self.n_agents)]

    @classmethod
    def from_preferences(
        cls,
        preferences: list[list[int]],
        reward_levels: list[float] | None = None,
        std: float = 0.1,
    ) -> RewardStructure:
        """
        Create reward structure from preference orderings.

        Args:
            preferences: List of preference orderings per agent (most preferred first).
            reward_levels: Reward values for each rank (default: linear from 0.9 to 0.1).
            std: Standard deviation for sampling.

        Returns:
            RewardStructure with means assigned according to preferences.
        """
        n_agents = len(preferences)
        n_arms = len(preferences[0])

        if reward_levels is None:
            reward_levels = np.linspace(0.9, 0.1, n_arms).tolist()

        means = np.zeros((n_agents, n_arms))
        for i, pref in enumerate(preferences):
            for rank, arm in enumerate(pref):
                means[i, arm] = reward_levels[rank]

        return cls(means=means, std=std)

    @classmethod
    def random(
        cls,
        n_agents: int,
        n_arms: int,
        std: float = 0.1,
        seed: int | None = None,
    ) -> RewardStructure:
        """Generate random reward structure."""
        rng = np.random.default_rng(seed)
        # Generate means in (0.1, 0.9) to stay safely in (0, 1)
        means = rng.uniform(0.1, 0.9, size=(n_agents, n_arms))
        return cls(means=means, std=std)


@dataclass
class Policy:
    """
    A probability distribution over arms.

    Attributes:
        probabilities: Array of probabilities summing to 1.
    """

    probabilities: NDArray[np.floating]

    def __post_init__(self) -> None:
        self.probabilities = np.asarray(self.probabilities, dtype=np.float64)
        if not np.isclose(self.probabilities.sum(), 1.0):
            raise ValueError("Policy probabilities must sum to 1")
        if np.any(self.probabilities < 0):
            raise ValueError("Policy probabilities must be non-negative")

    @property
    def n_arms(self) -> int:
        return len(self.probabilities)

    def sample_arm(self) -> int:
        """Sample an arm according to the policy."""
        return int(np.random.choice(self.n_arms, p=self.probabilities))

    @classmethod
    def uniform(cls, n_arms: int) -> Policy:
        """Create a uniform policy over all arms."""
        return cls(np.ones(n_arms) / n_arms)

    @classmethod
    def deterministic(cls, arm: int, n_arms: int) -> Policy:
        """Create a deterministic policy that always selects one arm."""
        probs = np.zeros(n_arms)
        probs[arm] = 1.0
        return cls(probs)


class MultiAgentBandit:
    """
    Multi-Agent Multi-Armed Bandit environment.

    Supports running experiments with different fairness objectives,
    tracking rewards, and computing regret.

    Attributes:
        reward_structure: The underlying reward distributions.
        estimates: Current estimated means (N x K matrix).
        arm_counts: Number of times each arm has been pulled.
        total_rewards: Cumulative rewards per agent.
        t: Current timestep.
    """

    def __init__(self, reward_structure: RewardStructure) -> None:
        self.reward_structure = reward_structure
        self.reset()

    def reset(self) -> None:
        """Reset the bandit to initial state."""
        n, k = self.reward_structure.n_agents, self.reward_structure.n_arms
        self.estimates = np.zeros((n, k))
        self.arm_counts = np.zeros(k, dtype=np.int64)
        self.total_rewards = np.zeros(n)
        self.t = 0
        self._reward_history: list[tuple[int, NDArray[np.floating]]] = []

    @property
    def n_agents(self) -> int:
        return self.reward_structure.n_agents

    @property
    def n_arms(self) -> int:
        return self.reward_structure.n_arms

    @property
    def true_means(self) -> NDArray[np.floating]:
        return self.reward_structure.means

    def pull(self, arm: int) -> NDArray[np.floating]:
        """
        Pull an arm and observe rewards for all agents.

        Args:
            arm: Index of the arm to pull.

        Returns:
            Array of rewards, one per agent.
        """
        rewards = self.reward_structure.sample(arm)

        # Update estimates using incremental mean
        self.arm_counts[arm] += 1
        n = self.arm_counts[arm]
        self.estimates[:, arm] += (rewards - self.estimates[:, arm]) / n

        # Track cumulative rewards
        self.total_rewards += rewards
        self.t += 1
        self._reward_history.append((arm, rewards.copy()))

        return rewards

    def get_confidence_radius(
        self,
        arm: int,
        alpha: float = 1.0,
    ) -> float:
        """
        Compute UCB-style confidence radius for an arm.

        Uses Hoeffding concentration: z = sqrt(2 * ln(NKt) / n_k)
        """
        if self.arm_counts[arm] == 0:
            return float("inf")

        n, k, t = self.n_agents, self.n_arms, max(self.t, 1)
        return alpha * np.sqrt(2 * np.log(n * k * t) / self.arm_counts[arm])

    def get_estimated_favorite_arms(
        self,
        agent: int,
        alpha: float = 1.0,
    ) -> NDArray[np.intp]:
        """
        Get estimated favorite arms using UCB-style confidence bounds.

        An arm k is in the estimated favorite set if:
        mu_hat[k] + alpha*z[k] >= mu_hat[j*] - alpha*z[j*]
        where j* is the empirically best arm.
        """
        estimates = self.estimates[agent]
        best_arm = int(np.argmax(estimates))
        z_best = self.get_confidence_radius(best_arm, alpha)
        lower_bound = estimates[best_arm] - z_best

        favorites = []
        for k in range(self.n_arms):
            z_k = self.get_confidence_radius(k, alpha)
            if estimates[k] + z_k >= lower_bound:
                favorites.append(k)

        return np.array(favorites, dtype=np.intp)

    def compute_utility(
        self,
        policy: Policy | NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """
        Compute expected utility for each agent under a policy.

        U_i(P) = sum_k p_k * mu_{i,k}
        """
        if isinstance(policy, Policy):
            p = policy.probabilities
        else:
            p = np.asarray(policy)
        return self.true_means @ p

    def compute_decision_share(
        self,
        policy: Policy | NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """
        Compute decision share for each agent under a policy.

        DS_i(P) = sum_{k in F_i} p_k
        """
        if isinstance(policy, Policy):
            p = policy.probabilities
        else:
            p = np.asarray(policy)

        shares = np.zeros(self.n_agents)
        for i in range(self.n_agents):
            favorites = self.reward_structure.get_favorite_arms(i)
            shares[i] = p[favorites].sum()

        return shares

    def get_reward_history(
        self,
    ) -> tuple[list[int], NDArray[np.floating]]:
        """Return history of arms pulled and rewards received."""
        if not self._reward_history:
            return [], np.array([])
        arms, rewards = zip(*self._reward_history)
        return list(arms), np.array(rewards)
