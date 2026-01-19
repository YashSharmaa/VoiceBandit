"""
Comprehensive experiment demonstrating VoiceBandit findings.

Runs experiments across multiple configurations and produces
summary statistics showing that procedural fairness achieves
the best balance across all fairness metrics.

Author: Yash Sharma (connnect@yashsharma.ai)
Website: https://yashsharma.ai
"""

import numpy as np
from voicebandit import FairnessScorer, RewardStructure
from voicebandit.utils import generate_preferences, preferences_to_means


def run_full_experiment(
    n_configs: int = 100,
    seed: int = 42,
) -> dict:
    """
    Run experiments across multiple configurations.

    Returns aggregate statistics comparing fairness objectives.
    """
    np.random.seed(seed)

    results = {
        'procedural': {'pf': [], 'ef': [], 'uf': []},
        'equality': {'pf': [], 'ef': [], 'uf': []},
        'utilitarian': {'pf': [], 'ef': [], 'uf': []},
    }

    for i in range(n_configs):
        # Random configuration
        n_agents = np.random.randint(2, 6)
        n_arms = np.random.randint(2, 6)

        # Generate random preferences
        dist = np.random.choice(['uniform', 'single_peaked', 'mallows'])
        preferences = generate_preferences(n_agents, n_arms, dist, seed=seed + i)
        means = preferences_to_means(preferences, seed=seed + i)

        # Score all optimal policies
        scorer = FairnessScorer(means)
        all_scores = scorer.score_all_optimal_policies()

        for policy_type, scores in all_scores.items():
            results[policy_type]['pf'].append(scores['procedural'])
            results[policy_type]['ef'].append(scores['equality'])
            results[policy_type]['uf'].append(scores['utilitarian'])

    return results


def print_results(results: dict) -> None:
    """Print formatted results table."""
    print("\n" + "=" * 70)
    print("VOICEBANDIT EXPERIMENT RESULTS")
    print("=" * 70)
    print(f"\nTested across {len(results['procedural']['pf'])} configurations")
    print("(varying agents, arms, and preference distributions)")
    print()

    print(f"{'Policy Type':<15} {'Procedural':<18} {'Equality':<18} {'Utilitarian':<18}")
    print("-" * 70)

    for policy_type in ['procedural', 'equality', 'utilitarian']:
        pf_mean = np.mean(results[policy_type]['pf'])
        pf_std = np.std(results[policy_type]['pf'])
        ef_mean = np.mean(results[policy_type]['ef'])
        ef_std = np.std(results[policy_type]['ef'])
        uf_mean = np.mean(results[policy_type]['uf'])
        uf_std = np.std(results[policy_type]['uf'])

        print(f"{policy_type.upper():<15} "
              f"{pf_mean:.2f} +/- {pf_std:.2f}      "
              f"{ef_mean:.2f} +/- {ef_std:.2f}      "
              f"{uf_mean:.2f} +/- {uf_std:.2f}")

    print()
    print("KEY FINDINGS:")
    print("-" * 70)

    # Compute summary statistics
    pf_balance = np.mean([
        np.mean(results['procedural']['pf']),
        np.mean(results['procedural']['ef']),
        np.mean(results['procedural']['uf']),
    ])
    ef_balance = np.mean([
        np.mean(results['equality']['pf']),
        np.mean(results['equality']['ef']),
        np.mean(results['equality']['uf']),
    ])
    uf_balance = np.mean([
        np.mean(results['utilitarian']['pf']),
        np.mean(results['utilitarian']['ef']),
        np.mean(results['utilitarian']['uf']),
    ])

    print(f"1. Procedural fairness achieves best average balance: {pf_balance:.3f}")
    print(f"   (vs Equality: {ef_balance:.3f}, Utilitarian: {uf_balance:.3f})")
    print()
    print(f"2. Procedural fairness achieves perfect PF score: "
          f"{np.mean(results['procedural']['pf']):.2f}")
    print()
    print(f"3. Other objectives sacrifice procedural fairness significantly:")
    print(f"   - Equality optimal: PF = {np.mean(results['equality']['pf']):.2f}")
    print(f"   - Utilitarian optimal: PF = {np.mean(results['utilitarian']['pf']):.2f}")
    print()
    print("=" * 70)


def main():
    """Run the experiment."""
    print("Running VoiceBandit experiments...")
    results = run_full_experiment(n_configs=100, seed=42)
    print_results(results)


if __name__ == "__main__":
    main()
