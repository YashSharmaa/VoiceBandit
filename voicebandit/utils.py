"""
Utility functions for VoiceBandit.

Includes preference generation, experiment helpers, and data loading.

Author: Yash Sharma (connnect@yashsharma.ai)
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray


def generate_preferences(
    n_agents: int,
    n_arms: int,
    distribution: Literal['uniform', 'single_peaked', 'mallows', 'impartial'] = 'uniform',
    phi: float = 0.5,
    seed: int | None = None,
) -> list[list[int]]:
    """
    Generate preference orderings for agents.

    Args:
        n_agents: Number of agents.
        n_arms: Number of arms/alternatives.
        distribution: Type of preference distribution.
        phi: Dispersion parameter for Mallows model (0=uniform, 1=identical).
        seed: Random seed.

    Returns:
        List of preference orderings (most preferred first).
    """
    rng = np.random.default_rng(seed)

    if distribution == 'uniform':
        # Each agent has a random permutation
        return [rng.permutation(n_arms).tolist() for _ in range(n_agents)]

    elif distribution == 'single_peaked':
        # Single-peaked preferences over a linear order
        preferences = []
        for _ in range(n_agents):
            peak = rng.integers(0, n_arms)
            # Build ordering from peak
            left = list(range(peak - 1, -1, -1))
            right = list(range(peak + 1, n_arms))
            ordering = [peak]

            while left or right:
                if not left:
                    ordering.append(right.pop(0))
                elif not right:
                    ordering.append(left.pop(0))
                elif rng.random() < 0.5:
                    ordering.append(left.pop(0))
                else:
                    ordering.append(right.pop(0))

            preferences.append(ordering)
        return preferences

    elif distribution == 'mallows':
        # Mallows model: starts from reference ranking, with phi controlling similarity
        reference = list(range(n_arms))
        preferences = []

        for _ in range(n_agents):
            # Generate by repeated insertion
            perm = []
            for item in reference:
                # Insert position based on phi
                pos = 0
                for j in range(len(perm) + 1):
                    if rng.random() < phi ** j:
                        pos = j
                        break
                    pos = j + 1
                perm.insert(min(pos, len(perm)), item)
            preferences.append(perm)

        return preferences

    elif distribution == 'impartial':
        # Impartial culture: uniform distribution over all permutations
        return [rng.permutation(n_arms).tolist() for _ in range(n_agents)]

    else:
        raise ValueError(f"Unknown distribution: {distribution}")


def preferences_to_means(
    preferences: list[list[int]],
    reward_levels: list[float] | None = None,
    mean_loc: float = 0.5,
    mean_scale: float = 0.25,
    seed: int | None = None,
) -> NDArray[np.floating]:
    """
    Convert preference orderings to reward means.

    Args:
        preferences: List of preference orderings per agent.
        reward_levels: Fixed reward levels for each rank.
        mean_loc: Center of Normal distribution for generating values.
        mean_scale: Scale of Normal distribution.
        seed: Random seed.

    Returns:
        Reward means matrix (N x K).
    """
    rng = np.random.default_rng(seed)
    n_agents = len(preferences)
    n_arms = len(preferences[0])

    if reward_levels is not None:
        # Use fixed levels
        means = np.zeros((n_agents, n_arms))
        for i, pref in enumerate(preferences):
            for rank, arm in enumerate(pref):
                means[i, arm] = reward_levels[rank]
    else:
        # Generate random values and assign by preference order
        means = np.zeros((n_agents, n_arms))
        for i, pref in enumerate(preferences):
            values = np.clip(
                rng.normal(mean_loc, mean_scale, n_arms),
                0.01, 0.99
            )
            values = np.sort(values)[::-1]  # Descending
            for rank, arm in enumerate(pref):
                means[i, arm] = values[rank]

    return means


def run_experiment(
    means: NDArray[np.floating],
    T: int = 10000,
    seed: int | None = None,
) -> dict:
    """
    Run a complete experiment comparing all fairness objectives.

    Args:
        means: Reward means matrix.
        T: Number of timesteps for learning.
        seed: Random seed.

    Returns:
        Dictionary with results for each fairness type.
    """
    from voicebandit.bandits import RewardStructure, MultiAgentBandit
    from voicebandit.algorithms import LearnPolicy
    from voicebandit.fairness import FairnessScorer
    from voicebandit.core import analyze_policy_stability

    if seed is not None:
        np.random.seed(seed)

    results = {}

    # Create scorer for optimal policies
    scorer = FairnessScorer(means)

    for fairness_type in ['procedural', 'equality', 'utilitarian']:
        # Get optimal policy
        optimal = scorer.get_optimal_policy(fairness_type)

        # Learn policy
        reward_struct = RewardStructure(means)
        bandit = MultiAgentBandit(reward_struct)
        learner = LearnPolicy(bandit, fairness_type)
        result = learner.run(T, track_scores=True)

        # Analyze
        learned_scores = scorer.score(result.final_policy)
        optimal_scores = scorer.score(optimal)
        stability = analyze_policy_stability(result.final_policy, means)

        results[fairness_type] = {
            'optimal_policy': optimal.tolist(),
            'learned_policy': result.final_policy.tolist(),
            'optimal_scores': optimal_scores,
            'learned_scores': learned_scores,
            'stability': stability,
            'arm_counts': result.arm_counts.tolist(),
        }

    return results


def print_experiment_summary(results: dict) -> None:
    """Print a formatted summary of experiment results."""
    print("\n" + "=" * 60)
    print("EXPERIMENT RESULTS SUMMARY")
    print("=" * 60)

    for fairness_type, data in results.items():
        print(f"\n--- {fairness_type.upper()} FAIRNESS ---")
        print(f"Optimal Policy: {np.round(data['optimal_policy'], 3)}")
        print(f"Learned Policy: {np.round(data['learned_policy'], 3)}")

        print("\nOptimal Policy Scores:")
        for k, v in data['optimal_scores'].items():
            print(f"  {k}: {v:.4f}")

        print("\nLearned Policy Scores:")
        for k, v in data['learned_scores'].items():
            print(f"  {k}: {v:.4f}")

        print(f"\nIn Procedural Core: {data['stability']['in_procedural_core']}")
        print(f"In Outcome Core: {data['stability']['in_outcome_core']}")

    print("\n" + "=" * 60)
