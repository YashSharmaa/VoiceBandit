<p align="center">
  <img src="assets/header.svg" alt="VoiceBandit - Procedural Fairness in Multi-Agent Decision-Making" width="100%">
</p>

<p align="center">
  <a href="#installation"><img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
  <a href="#testing"><img src="https://img.shields.io/badge/tests-75%20passed-brightgreen.svg" alt="Tests"></a>
</p>

# VoiceBandit

**Multi-agent bandit algorithms prioritizing equal decision-making influence over pure outcome optimization.**

VoiceBandit implements procedural fairness in multi-agent multi-armed bandits (MA-MAB), ensuring each agent has an equal voice in the decision-making process. Unlike traditional approaches that optimize for outcomes alone, this framework guarantees every participant equal representation.

## Key Findings

Experimental results across 100 configurations (varying agents, arms, preference distributions):

| Policy Type | Procedural Score | Equality Score | Utilitarian Score | Balance |
|-------------|------------------|----------------|-------------------|---------|
| **Procedural** | **1.00** | 0.97 | 0.95 | **0.972** |
| Equality | 0.46 | 1.00 | 0.77 | 0.743 |
| Utilitarian | 0.70 | 0.93 | 1.00 | 0.877 |

**Procedural fairness achieves the best average balance (0.972)** while guaranteeing perfect procedural scores. Other objectives sacrifice equal voice significantly.

## Installation

```bash
pip install voicebandit
```

Or install from source:

```bash
git clone https://github.com/yashsharma/VoiceBandit.git
cd VoiceBandit
pip install -e ".[all]"
```

## Quick Start

```python
import numpy as np
from voicebandit import MultiAgentBandit, RewardStructure, LearnPolicy, FairnessScorer

# Define reward structure (N agents x K arms)
means = np.array([
    [0.8, 0.3],  # Agent 0 prefers arm 0
    [0.4, 0.7],  # Agent 1 prefers arm 1
])

# Compute optimal fair policies
scorer = FairnessScorer(means)
policy = scorer.get_optimal_policy('procedural')
print(f"Procedurally fair policy: {policy}")  # [0.5, 0.5]

# Learn policy online
bandit = MultiAgentBandit(RewardStructure(means))
learner = LearnPolicy(bandit, 'procedural')
result = learner.run(T=5000)
print(f"Learned policy: {result.final_policy}")
```

## Core Concepts

### Procedural Fairness

Each agent receives exactly **1/N** of the total decision-making influence, allocated to their preferred choices. This ensures legitimacy through equal representation, not just balanced outcomes.

```python
from voicebandit import ProceduralFairness

pf = ProceduralFairness()
policy = pf.compute_optimal_policy(means)
# Maximizes Nash welfare subject to equal decision shares
```

### Equality Fairness

Minimizes variance in expected utilities across agents.

```python
from voicebandit import EqualityFairness

ef = EqualityFairness()
policy = ef.compute_optimal_policy(means)
# Minimizes pairwise utility disparities
```

### Utilitarian Fairness

Maximizes total welfare across all agents.

```python
from voicebandit import UtilitarianFairness

uf = UtilitarianFairness()
policy = uf.compute_optimal_policy(means)
# Selects arm with highest aggregate utility
```

## Core Stability

Procedurally fair policies lie in the **procedural core**, meaning no coalition of agents can profitably deviate.

```python
from voicebandit.core import is_in_procedural_core, analyze_policy_stability

stability = analyze_policy_stability(policy, means)
print(stability['in_procedural_core'])  # True for procedural policies
```

## API Reference

### Classes

| Class | Description |
|-------|-------------|
| `MultiAgentBandit` | Multi-agent bandit environment |
| `RewardStructure` | Defines reward distributions |
| `LearnPolicy` | Online learning algorithm |
| `FairnessScorer` | Computes fairness metrics |
| `ProceduralFairness` | Procedural fairness optimizer |
| `EqualityFairness` | Equality fairness optimizer |
| `UtilitarianFairness` | Utilitarian optimizer |

### Functions

| Function | Description |
|----------|-------------|
| `compute_utility_nash_welfare()` | Product of agent utilities |
| `compute_decision_share_nash_welfare()` | Product of decision shares |
| `is_in_procedural_core()` | Core stability check |
| `analyze_policy_stability()` | Comprehensive stability analysis |

## Testing

```bash
# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=voicebandit
```

All 75 tests pass, validating:
- Bandit framework correctness
- Fairness optimization accuracy
- Learning algorithm convergence
- Core stability properties

## Industry Applications

### Healthcare: Clinical Trial Resource Allocation

**Problem**: Hospitals in a research network must allocate limited trial slots across treatment arms. Each hospital has different patient populations with varying expected outcomes.

**Solution**: Procedural fairness ensures each hospital has equal say in which treatments are prioritized, preventing larger institutions from dominating decisions while maintaining reasonable overall efficacy.

```python
# Hospital preferences for treatment arms
means = np.array([
    [0.85, 0.60, 0.45],  # Hospital A: strong outcomes with Treatment 1
    [0.55, 0.80, 0.50],  # Hospital B: strong outcomes with Treatment 2
    [0.50, 0.55, 0.75],  # Hospital C: strong outcomes with Treatment 3
])
policy = scorer.get_optimal_policy('procedural')
# Each hospital gets 1/3 influence on trial allocation
```

### Finance: Portfolio Allocation for Fund Managers

**Problem**: Multiple fund managers within an investment firm must agree on portfolio weights. Each manager has different risk models and return expectations.

**Solution**: Procedural fairness gives each manager equal influence on the final portfolio, ensuring buy-in and accountability while the optimization balances their preferences.

```python
# Manager preferences for asset classes
means = np.array([
    [0.12, 0.08, 0.05],  # Manager 1: prefers equities
    [0.07, 0.09, 0.06],  # Manager 2: prefers bonds
    [0.06, 0.07, 0.08],  # Manager 3: prefers alternatives
])
policy = scorer.get_optimal_policy('procedural')
```

### Fintech: Lending Model Feature Selection

**Problem**: A lending platform must select which features to prioritize in their credit model. Different stakeholders (risk, growth, compliance) have conflicting priorities.

**Solution**: Procedural fairness ensures each stakeholder group has equal voice in feature prioritization, creating a defensible and balanced model.

```python
# Stakeholder preferences for model features
means = np.array([
    [0.90, 0.70, 0.50],  # Risk team: prefers conservative features
    [0.60, 0.85, 0.65],  # Growth team: prefers predictive features
    [0.80, 0.60, 0.90],  # Compliance: prefers explainable features
])
```

### Banking: ATM Network Optimization

**Problem**: A bank must decide which ATM locations to upgrade. Different regions have varying transaction volumes and customer bases.

**Solution**: Procedural fairness ensures each regional manager has equal influence, preventing high-volume urban regions from capturing all resources.

```python
# Regional preferences for ATM upgrades
means = np.array([
    [0.85, 0.40, 0.30],  # Urban region
    [0.45, 0.80, 0.55],  # Suburban region
    [0.35, 0.50, 0.75],  # Rural region
])
```

### Search Engines: Ad Auction Fairness

**Problem**: Multiple advertisers bid for ad slots. Smaller advertisers with relevant content get systematically outbid by larger players with bigger budgets.

**Solution**: Procedural fairness in the ranking algorithm ensures each advertiser category has proportional voice in slot allocation while maintaining relevance.

```python
# Advertiser category preferences for ad slots
means = np.array([
    [0.95, 0.70, 0.50],  # Large enterprise advertisers
    [0.65, 0.85, 0.60],  # Medium business advertisers
    [0.55, 0.60, 0.80],  # Small business advertisers
])
policy = scorer.get_optimal_policy('procedural')
# Balances exposure across advertiser tiers
```

### Digital Advertising: Campaign Budget Distribution

**Problem**: An agency manages campaigns for multiple brands. Each brand wants maximum exposure, but total budget is fixed.

**Solution**: Procedural fairness allocates budget influence equally, ensuring no single brand dominates regardless of historical spend.

```python
# Brand preferences for ad channels
means = np.array([
    [0.88, 0.62, 0.45],  # Brand A: strong on search
    [0.58, 0.82, 0.55],  # Brand B: strong on social
    [0.50, 0.58, 0.78],  # Brand C: strong on display
])
```

## Performance

Learning algorithms achieve sublinear regret:
- **Procedural Fairness**: O(T^gamma) where gamma < 1
- **Equality Fairness**: O(sqrt(KT log(NKT)))
- **Utilitarian Fairness**: O((N+alpha) sqrt(KT log(NKT)))

## Requirements

- Python 3.10+
- NumPy >= 1.24.0
- SciPy >= 1.11.0
- CVXPY >= 1.4.0

## Author

**Yash Sharma**
- Website: [yashsharma.ai](https://yashsharma.ai)
- LinkedIn: [linkedin.com/in/yashsharmaa](https://www.linkedin.com/in/yashsharmaa/)
- Email: connnect@yashsharma.ai

## License

MIT License - see [LICENSE](LICENSE) for details.

---

<p align="center">
  <i>Equal Voice | Core Stability | Nash Welfare Optimization</i>
</p>
