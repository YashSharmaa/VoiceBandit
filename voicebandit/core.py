"""
Core Stability and Nash Welfare for Multi-Agent Bandits.

Implements:
- Utility-based and decision-share-based Nash welfare
- Procedural and outcome core concepts
- Stability analysis for policies

Author: Yash Sharma (connnect@yashsharma.ai)
"""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from voicebandit.bandits import RewardStructure


def compute_utility_nash_welfare(
    policy: NDArray[np.floating],
    means: NDArray[np.floating],
) -> float:
    """
    Compute utility-based Nash welfare.

    NSW = prod_i U_i(P) = prod_i sum_k p_k * mu_{i,k}

    Args:
        policy: Probability distribution over arms.
        means: Reward means matrix (N x K).

    Returns:
        Nash welfare (product of utilities).
    """
    policy = np.asarray(policy)
    means = np.asarray(means)

    utilities = means @ policy
    # Handle zero utilities
    utilities = np.maximum(utilities, 1e-10)

    return float(np.prod(utilities))


def compute_decision_share_nash_welfare(
    policy: NDArray[np.floating],
    means: NDArray[np.floating],
) -> float:
    """
    Compute decision-share-based Nash welfare.

    NSW = prod_i DS_i(P) = prod_i sum_{k in F_i} p_k

    Args:
        policy: Probability distribution over arms.
        means: Reward means matrix (N x K).

    Returns:
        Decision-share Nash welfare.
    """
    policy = np.asarray(policy)
    means = np.asarray(means)
    n_agents = means.shape[0]

    decision_shares = []
    for i in range(n_agents):
        max_val = np.max(means[i])
        favorites = np.where(np.isclose(means[i], max_val))[0]
        ds = policy[favorites].sum()
        decision_shares.append(max(ds, 1e-10))

    return float(np.prod(decision_shares))


def get_favorite_arms(
    means: NDArray[np.floating],
) -> list[NDArray[np.intp]]:
    """Get favorite arms for each agent."""
    means = np.asarray(means)
    n_agents = means.shape[0]

    favorites = []
    for i in range(n_agents):
        max_val = np.max(means[i])
        fav = np.where(np.isclose(means[i], max_val))[0]
        favorites.append(fav)

    return favorites


def is_in_procedural_core(
    policy: NDArray[np.floating],
    means: NDArray[np.floating],
    tolerance: float = 1e-8,
) -> bool:
    """
    Check if a policy is in the procedural core.

    A policy is in the procedural core if no coalition A can deviate
    to a policy P' such that (|A|/N) * DS_i(P') >= DS_i(P) for all i in A,
    with at least one strict inequality.

    Args:
        policy: Policy to check.
        means: Reward means matrix.
        tolerance: Numerical tolerance.

    Returns:
        True if policy is in procedural core.
    """
    policy = np.asarray(policy)
    means = np.asarray(means)
    n_agents, n_arms = means.shape

    favorites = get_favorite_arms(means)

    # Current decision shares
    current_ds = np.zeros(n_agents)
    for i in range(n_agents):
        current_ds[i] = policy[favorites[i]].sum()

    # Check all possible coalitions
    for size in range(1, n_agents + 1):
        for coalition in combinations(range(n_agents), size):
            coalition = list(coalition)
            share = len(coalition) / n_agents

            # For each coalition, find their best deviation
            # The best deviation is to put all probability on their favorites
            # and see if scaled share improves everyone

            # Coalition members' collective favorites
            coalition_favs = set()
            for i in coalition:
                coalition_favs.update(favorites[i].tolist())

            # Best deviation: uniform over coalition favorites
            if coalition_favs:
                deviation = np.zeros(n_arms)
                for k in coalition_favs:
                    deviation[k] = 1 / len(coalition_favs)

                # Check if this deviation blocks the current policy
                all_improve = True
                strict_improve = False

                for i in coalition:
                    dev_ds = share * deviation[favorites[i]].sum()
                    if dev_ds < current_ds[i] - tolerance:
                        all_improve = False
                        break
                    if dev_ds > current_ds[i] + tolerance:
                        strict_improve = True

                if all_improve and strict_improve:
                    return False

    return True


def is_in_outcome_core(
    policy: NDArray[np.floating],
    means: NDArray[np.floating],
    tolerance: float = 1e-8,
) -> bool:
    """
    Check if a policy is in the outcome core.

    Similar to procedural core but uses utilities instead of decision shares.

    Args:
        policy: Policy to check.
        means: Reward means matrix.
        tolerance: Numerical tolerance.

    Returns:
        True if policy is in outcome core.
    """
    policy = np.asarray(policy)
    means = np.asarray(means)
    n_agents, n_arms = means.shape

    # Current utilities
    current_util = means @ policy

    # Check all possible coalitions
    for size in range(1, n_agents + 1):
        for coalition in combinations(range(n_agents), size):
            coalition = list(coalition)
            share = len(coalition) / n_agents

            # Try deviating to each arm
            for k in range(n_arms):
                deviation = np.zeros(n_arms)
                deviation[k] = 1.0

                # Check if this deviation blocks
                all_improve = True
                strict_improve = False

                for i in coalition:
                    dev_util = share * means[i, k]
                    if dev_util < current_util[i] - tolerance:
                        all_improve = False
                        break
                    if dev_util > current_util[i] + tolerance:
                        strict_improve = True

                if all_improve and strict_improve:
                    return False

    return True


def find_nash_welfare_policy(
    means: NDArray[np.floating],
    welfare_type: str = 'utility',
) -> NDArray[np.floating]:
    """
    Find the policy that maximizes Nash welfare.

    Args:
        means: Reward means matrix.
        welfare_type: 'utility' or 'decision_share'.

    Returns:
        Nash welfare maximizing policy.
    """
    import cvxpy as cp

    means = np.asarray(means)
    n_agents, n_arms = means.shape

    p = cp.Variable(n_arms, nonneg=True)
    constraints = [cp.sum(p) == 1]

    if welfare_type == 'utility':
        # Maximize prod_i (means[i] @ p)
        # Equivalent to max sum_i log(means[i] @ p)
        utilities = [means[i] @ p for i in range(n_agents)]
        objective = cp.Maximize(cp.sum([cp.log(u + 1e-10) for u in utilities]))

    elif welfare_type == 'decision_share':
        favorites = get_favorite_arms(means)
        fav_matrix = np.zeros((n_agents, n_arms))
        for i, fav in enumerate(favorites):
            fav_matrix[i, fav] = 1
        ds = fav_matrix @ p
        objective = cp.Maximize(cp.sum(cp.log(ds + 1e-10)))

    else:
        raise ValueError(f"Unknown welfare type: {welfare_type}")

    problem = cp.Problem(objective, constraints)

    try:
        problem.solve(solver=cp.ECOS)
        if p.value is None:
            problem.solve(solver=cp.SCS)
    except cp.SolverError:
        problem.solve(solver=cp.SCS)

    if p.value is None:
        return np.ones(n_arms) / n_arms

    return np.maximum(p.value, 0) / np.maximum(p.value, 0).sum()


def analyze_policy_stability(
    policy: NDArray[np.floating],
    means: NDArray[np.floating],
) -> dict:
    """
    Comprehensive stability analysis for a policy.

    Args:
        policy: Policy to analyze.
        means: Reward means matrix.

    Returns:
        Dictionary with stability metrics.
    """
    policy = np.asarray(policy)
    means = np.asarray(means)

    favorites = get_favorite_arms(means)
    utilities = means @ policy
    decision_shares = np.array([
        policy[favorites[i]].sum() for i in range(len(favorites))
    ])

    return {
        'in_procedural_core': is_in_procedural_core(policy, means),
        'in_outcome_core': is_in_outcome_core(policy, means),
        'utility_nash_welfare': compute_utility_nash_welfare(policy, means),
        'decision_share_nash_welfare': compute_decision_share_nash_welfare(policy, means),
        'utilities': utilities.tolist(),
        'decision_shares': decision_shares.tolist(),
        'min_utility': float(np.min(utilities)),
        'max_utility': float(np.max(utilities)),
        'min_decision_share': float(np.min(decision_shares)),
        'max_decision_share': float(np.max(decision_shares)),
        'utility_gini': _gini_coefficient(utilities),
        'decision_share_gini': _gini_coefficient(decision_shares),
    }


def _gini_coefficient(values: NDArray[np.floating]) -> float:
    """Compute Gini coefficient (0 = perfect equality, 1 = perfect inequality)."""
    values = np.asarray(values)
    n = len(values)
    if n == 0:
        return 0.0

    sorted_values = np.sort(values)
    cumsum = np.cumsum(sorted_values)
    return float((2 * np.sum((np.arange(1, n + 1) * sorted_values)) / (n * cumsum[-1])) - (n + 1) / n)
