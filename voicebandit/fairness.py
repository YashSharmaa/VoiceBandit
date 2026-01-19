"""
Fairness Objectives for Multi-Agent Multi-Armed Bandits.

Implements three fairness notions:
1. Procedural Fairness - Equal decision-making influence
2. Equality Fairness - Equal outcomes
3. Utilitarian Fairness - Maximum aggregate welfare

Author: Yash Sharma (connnect@yashsharma.ai)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, LinearConstraint

if TYPE_CHECKING:
    from voicebandit.bandits import RewardStructure


class FairnessObjective(ABC):
    """Abstract base class for fairness objectives."""

    @abstractmethod
    def compute_optimal_policy(
        self,
        means: NDArray[np.floating],
        favorite_arms: list[NDArray[np.intp]] | None = None,
    ) -> NDArray[np.floating]:
        """Compute the optimal policy under this fairness objective."""
        pass

    @abstractmethod
    def score(
        self,
        policy: NDArray[np.floating],
        means: NDArray[np.floating],
        optimal_policy: NDArray[np.floating] | None = None,
    ) -> float:
        """Score a policy under this fairness objective (0 to 1)."""
        pass


class ProceduralFairness(FairnessObjective):
    """
    Procedural Fairness: Equal decision-making influence.

    Each agent is allocated 1/N of the total probability mass
    to place on their favorite arm(s). Ties are broken by
    maximizing decision-share-based Nash welfare.
    """

    def compute_optimal_policy(
        self,
        means: NDArray[np.floating],
        favorite_arms: list[NDArray[np.intp]] | None = None,
    ) -> NDArray[np.floating]:
        """
        Compute procedurally fair policy using convex optimization.

        Maximizes decision-share Nash welfare subject to each agent
        having exactly 1/N decision share on their favorite arms.
        """
        means = np.asarray(means)
        n_agents, n_arms = means.shape

        if favorite_arms is None:
            favorite_arms = []
            for i in range(n_agents):
                max_val = np.max(means[i])
                favorites = np.where(np.isclose(means[i], max_val))[0]
                favorite_arms.append(favorites)

        # Decision variables
        p = cp.Variable(n_arms, nonneg=True)  # Policy
        y = cp.Variable((n_agents, n_arms), nonneg=True)  # Decision shares

        constraints = [
            cp.sum(p) == 1,  # Policy sums to 1
        ]

        # Each agent gets exactly 1/N decision share on their favorites
        for i in range(n_agents):
            fav = favorite_arms[i]
            constraints.append(cp.sum(y[i, fav]) == 1 / n_agents)
            # Non-favorite arms get 0 decision share
            non_fav = [k for k in range(n_arms) if k not in fav]
            for k in non_fav:
                constraints.append(y[i, k] == 0)

        # Total decision share on each arm equals policy probability
        for k in range(n_arms):
            constraints.append(cp.sum(y[:, k]) == p[k])

        # Maximize decision-share Nash welfare: prod_i sum_{j in F_i} p_j
        # Equivalent to: sum_i log(sum_{j in F_i} p_j)
        # Since each agent has exactly 1/N on favorites, we maximize NSW
        # by ensuring fair distribution when favorites overlap

        # Create binary indicator matrix for favorites
        fav_matrix = np.zeros((n_agents, n_arms))
        for i, fav in enumerate(favorite_arms):
            fav_matrix[i, fav] = 1

        # Objective: maximize sum of log of decision shares
        # Decision share for agent i = sum_{k in F_i} p[k]
        ds = fav_matrix @ p  # Decision share vector

        # Use log-sum for Nash welfare (need to ensure ds > 0)
        objective = cp.Maximize(cp.sum(cp.log(ds + 1e-10)))

        problem = cp.Problem(objective, constraints)

        try:
            problem.solve(solver=cp.ECOS, abstol=1e-8, reltol=1e-8)
            if p.value is None:
                # Fallback: try SCS solver
                problem.solve(solver=cp.SCS, eps=1e-8)
        except cp.SolverError:
            problem.solve(solver=cp.SCS, eps=1e-8)

        if p.value is None:
            # Fallback to equal distribution on favorite arms
            policy = np.zeros(n_arms)
            for i, fav in enumerate(favorite_arms):
                policy[fav] += 1 / (n_agents * len(fav))
            return policy / policy.sum()

        return np.maximum(p.value, 0) / np.maximum(p.value, 0).sum()

    def score(
        self,
        policy: NDArray[np.floating],
        means: NDArray[np.floating],
        optimal_policy: NDArray[np.floating] | None = None,
    ) -> float:
        """
        Compute procedural fairness score using optimization.

        The score represents how much decision share can be allocated
        to agents' favorite arms under the given policy.
        """
        policy = np.asarray(policy)
        means = np.asarray(means)
        n_agents, n_arms = means.shape

        # Get favorite arms
        favorite_arms = []
        for i in range(n_agents):
            max_val = np.max(means[i])
            favorites = np.where(np.isclose(means[i], max_val))[0]
            favorite_arms.append(favorites)

        # Solve the scoring optimization problem
        # max sum_i sum_{j in F_i} y_ij
        # s.t. sum_{j in F_i} y_ij <= 1/N for all i
        #      sum_{i: j in F_i} y_ij <= p_j for all j
        #      y_ij = 0 for j not in F_i

        y = cp.Variable((n_agents, n_arms), nonneg=True)

        constraints = []
        for i in range(n_agents):
            fav = favorite_arms[i]
            constraints.append(cp.sum(y[i, fav]) <= 1 / n_agents)
            non_fav = [k for k in range(n_arms) if k not in fav]
            for k in non_fav:
                constraints.append(y[i, k] == 0)

        for k in range(n_arms):
            # Sum over agents who have k as favorite
            agents_with_k = [i for i in range(n_agents) if k in favorite_arms[i]]
            if agents_with_k:
                constraints.append(cp.sum(y[agents_with_k, k]) <= policy[k])

        objective = cp.Maximize(cp.sum(y))
        problem = cp.Problem(objective, constraints)

        try:
            problem.solve(solver=cp.ECOS)
        except cp.SolverError:
            problem.solve(solver=cp.SCS)

        if y.value is None:
            return 0.0

        return float(np.sum(y.value))


class EqualityFairness(FairnessObjective):
    """
    Equality Fairness: Minimize inequality in expected rewards.

    Minimizes pairwise variance in expected utilities across agents.
    """

    def compute_optimal_policy(
        self,
        means: NDArray[np.floating],
        favorite_arms: list[NDArray[np.intp]] | None = None,
    ) -> NDArray[np.floating]:
        """
        Compute equality-fair policy by minimizing reward disparity.

        Minimizes: 2/(N(N-1)) * sum_{i>j} (U_i - U_j)^2
        """
        means = np.asarray(means)
        n_agents, n_arms = means.shape

        # Use scipy for quadratic optimization
        # Objective: sum_{i>j} (sum_k p_k * (mu_ik - mu_jk))^2
        def disparity(p: NDArray[np.floating]) -> float:
            utilities = means @ p
            total = 0.0
            for i in range(n_agents):
                for j in range(i + 1, n_agents):
                    total += (utilities[i] - utilities[j]) ** 2
            return 2 / (n_agents * (n_agents - 1)) * total

        # Constraints: sum(p) = 1, p >= 0
        constraints = LinearConstraint(np.ones(n_arms), 1, 1)
        bounds = [(0, 1) for _ in range(n_arms)]

        # Start from uniform
        x0 = np.ones(n_arms) / n_arms

        result = minimize(
            disparity,
            x0,
            method='SLSQP',
            constraints=constraints,
            bounds=bounds,
        )

        return np.maximum(result.x, 0) / np.maximum(result.x, 0).sum()

    def score(
        self,
        policy: NDArray[np.floating],
        means: NDArray[np.floating],
        optimal_policy: NDArray[np.floating] | None = None,
    ) -> float:
        """
        Compute equality fairness score.

        EF = 1 - |D(P) - D(P*)|
        where D(P) is the disparity under policy P.
        """
        policy = np.asarray(policy)
        means = np.asarray(means)
        n_agents = means.shape[0]

        def disparity(p: NDArray[np.floating]) -> float:
            utilities = means @ p
            total = 0.0
            for i in range(n_agents):
                for j in range(i + 1, n_agents):
                    total += (utilities[i] - utilities[j]) ** 2
            return 2 / (n_agents * (n_agents - 1)) * total

        d_policy = disparity(policy)

        if optimal_policy is None:
            optimal_policy = self.compute_optimal_policy(means)

        d_optimal = disparity(optimal_policy)

        return 1.0 - abs(d_policy - d_optimal)


class UtilitarianFairness(FairnessObjective):
    """
    Utilitarian Fairness: Maximize aggregate welfare.

    Maximizes the sum of expected utilities across all agents.
    """

    def compute_optimal_policy(
        self,
        means: NDArray[np.floating],
        favorite_arms: list[NDArray[np.intp]] | None = None,
    ) -> NDArray[np.floating]:
        """
        Compute utilitarian-optimal policy.

        The optimal policy places all probability on the arm
        with maximum aggregate reward.
        """
        means = np.asarray(means)
        n_arms = means.shape[1]

        # Sum of means across agents for each arm
        aggregate = means.sum(axis=0)
        best_arm = int(np.argmax(aggregate))

        policy = np.zeros(n_arms)
        policy[best_arm] = 1.0
        return policy

    def score(
        self,
        policy: NDArray[np.floating],
        means: NDArray[np.floating],
        optimal_policy: NDArray[np.floating] | None = None,
    ) -> float:
        """
        Compute utilitarian fairness score.

        UF = sum_i sum_k p_k * mu_ik / max achievable utility
        """
        policy = np.asarray(policy)
        means = np.asarray(means)

        if optimal_policy is None:
            optimal_policy = self.compute_optimal_policy(means)

        utility = np.sum(means @ policy)
        max_utility = np.sum(means @ optimal_policy)

        if max_utility == 0:
            return 1.0

        return utility / max_utility


@dataclass
class FairnessScorer:
    """
    Utility class to score policies across all fairness objectives.

    Attributes:
        means: The reward means matrix (N x K).
        procedural: ProceduralFairness scorer.
        equality: EqualityFairness scorer.
        utilitarian: UtilitarianFairness scorer.
    """

    means: NDArray[np.floating]
    _procedural: ProceduralFairness | None = None
    _equality: EqualityFairness | None = None
    _utilitarian: UtilitarianFairness | None = None
    _optimal_policies: dict | None = None

    def __post_init__(self) -> None:
        self.means = np.asarray(self.means)
        self._procedural = ProceduralFairness()
        self._equality = EqualityFairness()
        self._utilitarian = UtilitarianFairness()
        self._optimal_policies = {}

    def get_optimal_policy(self, fairness_type: str) -> NDArray[np.floating]:
        """Get or compute the optimal policy for a fairness type."""
        if fairness_type not in self._optimal_policies:
            if fairness_type == 'procedural':
                self._optimal_policies[fairness_type] = \
                    self._procedural.compute_optimal_policy(self.means)
            elif fairness_type == 'equality':
                self._optimal_policies[fairness_type] = \
                    self._equality.compute_optimal_policy(self.means)
            elif fairness_type == 'utilitarian':
                self._optimal_policies[fairness_type] = \
                    self._utilitarian.compute_optimal_policy(self.means)
            else:
                raise ValueError(f"Unknown fairness type: {fairness_type}")

        return self._optimal_policies[fairness_type]

    def score(
        self,
        policy: NDArray[np.floating],
    ) -> dict[str, float]:
        """
        Score a policy on all three fairness metrics.

        Returns:
            Dictionary with 'procedural', 'equality', 'utilitarian' scores.
        """
        policy = np.asarray(policy)

        return {
            'procedural': self._procedural.score(
                policy, self.means,
                self.get_optimal_policy('procedural')
            ),
            'equality': self._equality.score(
                policy, self.means,
                self.get_optimal_policy('equality')
            ),
            'utilitarian': self._utilitarian.score(
                policy, self.means,
                self.get_optimal_policy('utilitarian')
            ),
        }

    def score_all_optimal_policies(self) -> dict[str, dict[str, float]]:
        """
        Compute scores for all optimal policies.

        Returns:
            Nested dict: {policy_type: {score_type: value}}
        """
        results = {}
        for policy_type in ['procedural', 'equality', 'utilitarian']:
            policy = self.get_optimal_policy(policy_type)
            results[policy_type] = self.score(policy)
        return results
