"""
VoiceBandit: Multi-agent bandit algorithms prioritizing equal decision-making influence.

A framework implementing procedural fairness in multi-agent multi-armed bandits,
ensuring each agent has equal voice in decision-making processes.

Author: Yash Sharma (connnect@yashsharma.ai)
Website: https://yashsharma.ai
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
"""

__version__ = "1.0.0"
__author__ = "Yash Sharma"
__email__ = "connnect@yashsharma.ai"

from voicebandit.bandits import MultiAgentBandit, RewardStructure
from voicebandit.fairness import (
    ProceduralFairness,
    EqualityFairness,
    UtilitarianFairness,
    FairnessScorer,
)
from voicebandit.algorithms import (
    LearnPolicy,
    ProceduralFairnessOptimizer,
    EqualityFairnessOptimizer,
    UtilitarianFairnessOptimizer,
)
from voicebandit.core import (
    compute_utility_nash_welfare,
    compute_decision_share_nash_welfare,
    is_in_procedural_core,
    is_in_outcome_core,
)

__all__ = [
    # Core classes
    "MultiAgentBandit",
    "RewardStructure",
    # Fairness
    "ProceduralFairness",
    "EqualityFairness",
    "UtilitarianFairness",
    "FairnessScorer",
    # Algorithms
    "LearnPolicy",
    "ProceduralFairnessOptimizer",
    "EqualityFairnessOptimizer",
    "UtilitarianFairnessOptimizer",
    # Core stability
    "compute_utility_nash_welfare",
    "compute_decision_share_nash_welfare",
    "is_in_procedural_core",
    "is_in_outcome_core",
]
