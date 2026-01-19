"""
Basic example demonstrating VoiceBandit usage.

This example shows how to:
1. Create a multi-agent bandit
2. Compute optimal policies for different fairness objectives
3. Run learning algorithms
4. Analyze results

Author: Yash Sharma (connnect@yashsharma.ai)
Website: https://yashsharma.ai
"""

import numpy as np

from voicebandit import (
    MultiAgentBandit,
    RewardStructure,
    LearnPolicy,
    FairnessScorer,
)
from voicebandit.core import analyze_policy_stability


def main():
    """Run basic example."""
    np.random.seed(42)

    print("=" * 60)
    print("VoiceBandit: Procedural Fairness in Multi-Agent Bandits")
    print("=" * 60)

    # Create a simple reward structure
    # Agent 0 prefers arm 0, Agent 1 prefers arm 1
    means = np.array([
        [0.8, 0.3],  # Agent 0: arm 0 is favorite
        [0.4, 0.7],  # Agent 1: arm 1 is favorite
    ])

    print("\n--- Reward Structure ---")
    print(f"Agent 0 rewards: {means[0]}")
    print(f"Agent 1 rewards: {means[1]}")

    # Create fairness scorer
    scorer = FairnessScorer(means)

    # Compute optimal policies for each fairness type
    print("\n--- Optimal Policies ---")
    for fairness_type in ['procedural', 'equality', 'utilitarian']:
        policy = scorer.get_optimal_policy(fairness_type)
        scores = scorer.score(policy)
        print(f"\n{fairness_type.upper()} optimal policy: {np.round(policy, 3)}")
        print(f"  Procedural score: {scores['procedural']:.3f}")
        print(f"  Equality score:   {scores['equality']:.3f}")
        print(f"  Utilitarian score:{scores['utilitarian']:.3f}")

    # Run learning algorithm
    print("\n--- Learning Procedural Fairness ---")
    reward_struct = RewardStructure(means, std=0.1)
    bandit = MultiAgentBandit(reward_struct)

    learner = LearnPolicy(bandit, 'procedural', gamma=0.7, alpha=1.0)
    result = learner.run(T=5000, track_scores=True, score_interval=500)

    print(f"\nLearned policy: {np.round(result.final_policy, 3)}")
    print(f"Arm pull counts: {result.arm_counts}")

    # Analyze stability
    print("\n--- Stability Analysis ---")
    stability = analyze_policy_stability(result.final_policy, means)
    print(f"In procedural core: {stability['in_procedural_core']}")
    print(f"In outcome core:    {stability['in_outcome_core']}")
    print(f"Utility Nash welfare:       {stability['utility_nash_welfare']:.4f}")
    print(f"Decision share Nash welfare:{stability['decision_share_nash_welfare']:.4f}")
    print(f"Utilities:        {[round(u, 3) for u in stability['utilities']]}")
    print(f"Decision shares:  {[round(d, 3) for d in stability['decision_shares']]}")

    print("\n" + "=" * 60)
    print("Example complete!")


if __name__ == "__main__":
    main()
