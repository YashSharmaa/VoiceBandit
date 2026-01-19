"""
Learning Algorithms for Fair Multi-Agent Multi-Armed Bandits.

Implements Algorithm 1 (LearnPolicy) and specific optimization steps
for Procedural, Equality, and Utilitarian fairness objectives.

Author: Yash Sharma (connnect@yashsharma.ai)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal

import cvxpy as cp
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, LinearConstraint

from voicebandit.bandits import MultiAgentBandit, Policy


class FairnessOptimizer(ABC):
    """Abstract base class for fairness-specific optimization steps."""

    @abstractmethod
    def optimize(
        self,
        estimates: NDArray[np.floating],
        arm_counts: NDArray[np.intp],
        t: int,
        alpha: float,
    ) -> NDArray[np.floating]:
        """
        Compute optimal policy given current estimates.

        Args:
            estimates: Current reward estimates (N x K).
            arm_counts: Number of times each arm has been pulled.
            t: Current timestep.
            alpha: Exploration parameter.

        Returns:
            Optimal policy probabilities.
        """
        pass


class ProceduralFairnessOptimizer(FairnessOptimizer):
    """
    Optimizer for procedural fairness.

    Uses UCB-style confidence bounds to estimate favorite arms,
    then solves the procedural fairness optimization problem.
    """

    def __init__(self, gamma: float = 0.7) -> None:
        """
        Initialize optimizer.

        Args:
            gamma: Exploration decay parameter in (0, 1).
        """
        if not 0 < gamma < 1:
            raise ValueError("gamma must be in (0, 1)")
        self.gamma = gamma

    def optimize(
        self,
        estimates: NDArray[np.floating],
        arm_counts: NDArray[np.intp],
        t: int,
        alpha: float,
    ) -> NDArray[np.floating]:
        """Compute procedurally fair policy."""
        n_agents, n_arms = estimates.shape

        # Random exploration with decaying probability
        if np.random.random() < t ** (-(1 - self.gamma)):
            return np.ones(n_arms) / n_arms

        # Compute confidence radii
        z = np.zeros(n_arms)
        for k in range(n_arms):
            if arm_counts[k] > 0:
                z[k] = np.sqrt(2 * np.log(n_agents * n_arms * t) / arm_counts[k])
            else:
                z[k] = float('inf')

        # Estimate favorite arms for each agent
        favorite_arms = []
        for i in range(n_agents):
            best_arm = int(np.argmax(estimates[i]))
            lower_bound = estimates[i, best_arm] - alpha * z[best_arm]

            favorites = []
            for k in range(n_arms):
                if estimates[i, k] + alpha * z[k] >= lower_bound:
                    favorites.append(k)

            favorite_arms.append(np.array(favorites, dtype=np.intp))

        # Solve procedural fairness optimization
        return self._solve_pf_optimization(estimates, favorite_arms, n_agents, n_arms)

    def _solve_pf_optimization(
        self,
        estimates: NDArray[np.floating],
        favorite_arms: list[NDArray[np.intp]],
        n_agents: int,
        n_arms: int,
    ) -> NDArray[np.floating]:
        """Solve the procedural fairness optimization with Nash welfare tie-breaking."""
        p = cp.Variable(n_arms, nonneg=True)
        y = cp.Variable((n_agents, n_arms), nonneg=True)

        constraints = [cp.sum(p) == 1]

        for i in range(n_agents):
            fav = favorite_arms[i]
            constraints.append(cp.sum(y[i, fav]) == 1 / n_agents)
            non_fav = [k for k in range(n_arms) if k not in fav]
            for k in non_fav:
                constraints.append(y[i, k] == 0)

        for k in range(n_arms):
            constraints.append(cp.sum(y[:, k]) == p[k])

        # Decision share Nash welfare objective
        fav_matrix = np.zeros((n_agents, n_arms))
        for i, fav in enumerate(favorite_arms):
            fav_matrix[i, fav] = 1

        ds = fav_matrix @ p
        objective = cp.Maximize(cp.sum(cp.log(ds + 1e-10)))

        problem = cp.Problem(objective, constraints)

        try:
            problem.solve(solver=cp.ECOS, abstol=1e-8, reltol=1e-8)
            if p.value is None:
                problem.solve(solver=cp.SCS, eps=1e-8)
        except cp.SolverError:
            problem.solve(solver=cp.SCS, eps=1e-8)

        if p.value is None:
            # Fallback
            policy = np.zeros(n_arms)
            for i, fav in enumerate(favorite_arms):
                policy[fav] += 1 / (n_agents * len(fav))
            return policy / policy.sum()

        return np.maximum(p.value, 0) / np.maximum(p.value, 0).sum()


class EqualityFairnessOptimizer(FairnessOptimizer):
    """
    Optimizer for equality fairness.

    Balances exploration and exploitation using UCB-style bonuses
    while minimizing reward disparity across agents.
    """

    def optimize(
        self,
        estimates: NDArray[np.floating],
        arm_counts: NDArray[np.intp],
        t: int,
        alpha: float,
    ) -> NDArray[np.floating]:
        """Compute equality-fair policy with exploration bonus."""
        n_agents, n_arms = estimates.shape

        # Confidence radii
        z = np.zeros(n_arms)
        for k in range(n_arms):
            if arm_counts[k] > 0:
                z[k] = np.sqrt(2 * np.log(n_agents * n_arms * t) / arm_counts[k])
            else:
                z[k] = np.sqrt(2 * np.log(n_agents * n_arms * t))

        def objective(p: NDArray[np.floating]) -> float:
            # Disparity term
            utilities = estimates @ p
            disparity = 0.0
            for i in range(n_agents):
                for j in range(i + 1, n_agents):
                    disparity += (utilities[i] - utilities[j]) ** 2
            disparity *= 2 / (n_agents * (n_agents - 1))

            # Exploration bonus (negative because we minimize)
            bonus = -alpha * np.sum(p * z)

            return disparity + bonus

        constraints = LinearConstraint(np.ones(n_arms), 1, 1)
        bounds = [(0, 1) for _ in range(n_arms)]
        x0 = np.ones(n_arms) / n_arms

        result = minimize(
            objective,
            x0,
            method='SLSQP',
            constraints=constraints,
            bounds=bounds,
        )

        return np.maximum(result.x, 0) / np.maximum(result.x, 0).sum()


class UtilitarianFairnessOptimizer(FairnessOptimizer):
    """
    Optimizer for utilitarian fairness.

    Uses UCB-style optimization to maximize aggregate welfare.
    """

    def optimize(
        self,
        estimates: NDArray[np.floating],
        arm_counts: NDArray[np.intp],
        t: int,
        alpha: float,
    ) -> NDArray[np.floating]:
        """Compute utilitarian-optimal policy with exploration bonus."""
        n_agents, n_arms = estimates.shape

        # Confidence radii
        z = np.zeros(n_arms)
        for k in range(n_arms):
            if arm_counts[k] > 0:
                z[k] = np.sqrt(2 * np.log(n_agents * n_arms * t) / arm_counts[k])
            else:
                z[k] = np.sqrt(2 * np.log(n_agents * n_arms * t))

        def objective(p: NDArray[np.floating]) -> float:
            # Total utility (negative because we minimize)
            total_utility = np.sum(estimates @ p)
            # Exploration bonus
            bonus = alpha * np.sum(p * z)
            return -(total_utility + bonus)

        constraints = LinearConstraint(np.ones(n_arms), 1, 1)
        bounds = [(0, 1) for _ in range(n_arms)]
        x0 = np.ones(n_arms) / n_arms

        result = minimize(
            objective,
            x0,
            method='SLSQP',
            constraints=constraints,
            bounds=bounds,
        )

        return np.maximum(result.x, 0) / np.maximum(result.x, 0).sum()


@dataclass
class LearningResult:
    """
    Result of running a learning algorithm.

    Attributes:
        final_policy: The learned policy.
        policy_history: List of policies at each timestep.
        score_history: Fairness scores over time.
        regret: Cumulative regret over time.
        arm_counts: Final arm pull counts.
    """

    final_policy: NDArray[np.floating]
    policy_history: list[NDArray[np.floating]]
    score_history: dict[str, list[float]]
    total_rewards: NDArray[np.floating]
    arm_counts: NDArray[np.intp]


class LearnPolicy:
    """
    Main learning algorithm for multi-agent bandits.

    Implements Algorithm 1 from the paper, supporting
    procedural, equality, and utilitarian fairness objectives.
    """

    OPTIMIZERS = {
        'procedural': ProceduralFairnessOptimizer,
        'equality': EqualityFairnessOptimizer,
        'utilitarian': UtilitarianFairnessOptimizer,
    }

    def __init__(
        self,
        bandit: MultiAgentBandit,
        fairness_type: Literal['procedural', 'equality', 'utilitarian'],
        alpha: float = 1.0,
        gamma: float = 0.7,
    ) -> None:
        """
        Initialize the learning algorithm.

        Args:
            bandit: The multi-agent bandit environment.
            fairness_type: Type of fairness to optimize.
            alpha: UCB exploration parameter.
            gamma: Exploration decay for procedural fairness.
        """
        self.bandit = bandit
        self.fairness_type = fairness_type
        self.alpha = alpha
        self.gamma = gamma

        if fairness_type == 'procedural':
            self.optimizer = ProceduralFairnessOptimizer(gamma)
        elif fairness_type == 'equality':
            self.optimizer = EqualityFairnessOptimizer()
        elif fairness_type == 'utilitarian':
            self.optimizer = UtilitarianFairnessOptimizer()
        else:
            raise ValueError(f"Unknown fairness type: {fairness_type}")

    def run(
        self,
        T: int,
        track_scores: bool = True,
        score_interval: int = 100,
    ) -> LearningResult:
        """
        Run the learning algorithm for T timesteps.

        Args:
            T: Total number of timesteps.
            track_scores: Whether to compute fairness scores during learning.
            score_interval: Interval for score computation (for efficiency).

        Returns:
            LearningResult with learned policy and history.
        """
        self.bandit.reset()
        n_arms = self.bandit.n_arms

        policy_history = []
        score_history = {'procedural': [], 'equality': [], 'utilitarian': []}

        # Initialize: pull each arm once
        for k in range(n_arms):
            self.bandit.pull(k)

        current_policy = np.ones(n_arms) / n_arms

        # Main loop
        for t in range(n_arms, T):
            # Optimization step
            current_policy = self.optimizer.optimize(
                self.bandit.estimates,
                self.bandit.arm_counts,
                t + 1,
                self.alpha,
            )

            # Sample and pull arm
            arm = int(np.random.choice(n_arms, p=current_policy))
            self.bandit.pull(arm)

            # Track progress
            policy_history.append(current_policy.copy())

            if track_scores and t % score_interval == 0:
                from voicebandit.fairness import FairnessScorer
                scorer = FairnessScorer(self.bandit.true_means)
                scores = scorer.score(current_policy)
                for key in scores:
                    score_history[key].append(scores[key])

        return LearningResult(
            final_policy=current_policy,
            policy_history=policy_history,
            score_history=score_history,
            total_rewards=self.bandit.total_rewards.copy(),
            arm_counts=self.bandit.arm_counts.copy(),
        )


def compute_regret(
    bandit: MultiAgentBandit,
    learned_policy: NDArray[np.floating],
    optimal_policy: NDArray[np.floating],
    fairness_type: Literal['procedural', 'equality', 'utilitarian'],
    T: int,
) -> float:
    """
    Compute regret for a fairness objective.

    Different fairness types have different regret definitions.
    """
    from voicebandit.fairness import (
        ProceduralFairness, EqualityFairness, UtilitarianFairness
    )

    if fairness_type == 'procedural':
        # Count favorite set mismatches (simplified)
        true_favorites = bandit.reward_structure.get_all_favorite_arms()
        learned_favorites = [
            bandit.get_estimated_favorite_arms(i) for i in range(bandit.n_agents)
        ]
        mismatches = sum(
            1 for i in range(bandit.n_agents)
            if not np.array_equal(
                np.sort(true_favorites[i]),
                np.sort(learned_favorites[i])
            )
        )
        return float(mismatches)

    elif fairness_type == 'equality':
        ef = EqualityFairness()
        def disparity(p):
            utilities = bandit.true_means @ p
            total = 0.0
            n = bandit.n_agents
            for i in range(n):
                for j in range(i + 1, n):
                    total += (utilities[i] - utilities[j]) ** 2
            return 2 / (n * (n - 1)) * total
        return abs(disparity(learned_policy) - disparity(optimal_policy)) * T

    elif fairness_type == 'utilitarian':
        learned_utility = np.sum(bandit.true_means @ learned_policy)
        optimal_utility = np.sum(bandit.true_means @ optimal_policy)
        return (optimal_utility - learned_utility) * T

    raise ValueError(f"Unknown fairness type: {fairness_type}")
