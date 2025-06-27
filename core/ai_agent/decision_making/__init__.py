"""
JAILA AI-Agent Decision Making Module
Phase 5B: Advanced Decision Making Under Uncertainty

This module provides sophisticated decision-making capabilities for legal analysis,
including uncertainty quantification, Bayesian inference, scenario analysis,
and risk-weighted recommendations.
"""

from .uncertainty_types import (
    UncertaintyType,
    UncertaintySource,
    UncertaintyMeasurement,
    UncertaintyContext,
    ConfidenceInterval,
    EvidenceQuality,
    combine_uncertainties,
    calculate_confidence_interval
)

from .uncertainty_engine import (
    UncertaintyEngine,
    UncertaintyCalculator,
    create_uncertainty_engine
)

from .bayesian_inference import (
    BayesianInferenceEngine,
    PriorDistribution,
    LikelihoodFunction,
    BayesianUpdate,
    EvidenceType,
    PriorType,
    create_bayesian_engine,
    create_legal_prior
)

from .decision_theory_engine import (
    DecisionTheoryEngine,
    DecisionContext,
    DecisionRecommendation,
    DecisionOutcome,
    DecisionStrategy,
    RiskTolerance,
    OutcomeType,
    create_decision_theory_engine
)

__all__ = [
    # Uncertainty Types
    'UncertaintyType',
    'UncertaintySource',
    'UncertaintyMeasurement',
    'UncertaintyContext', 
    'ConfidenceInterval',
    'EvidenceQuality',
    'combine_uncertainties',
    'calculate_confidence_interval',
    
    # Core Engines
    'UncertaintyEngine',
    'UncertaintyCalculator',
    'create_uncertainty_engine',
    'BayesianInferenceEngine',
    'DecisionTheoryEngine',
    
    # Bayesian Components
    'PriorDistribution',
    'LikelihoodFunction',
    'BayesianUpdate',
    'EvidenceType',
    'PriorType',
    'create_bayesian_engine',
    'create_legal_prior',
    
    # Decision Components
    'DecisionContext',
    'DecisionRecommendation',
    'DecisionOutcome',
    'DecisionStrategy',
    'RiskTolerance',
    'OutcomeType',
    'create_decision_theory_engine'
]

__version__ = "5.2.0"
__status__ = "Phase 5B Implementation" 