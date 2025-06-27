# Legal Reasoning Package - Phase 4
"""
Phase 4: Legal Reasoning Engine

This package provides comprehensive legal reasoning capabilities including:
- Subsumption analysis (fact-to-rule matching)
- Risk assessment and outcome prediction
- Conflict resolution for contradictory sources
- Legal synthesis and recommendation generation
"""

# Core engines
from .legal_reasoning_engine import (
    LegalReasoningEngine,
    LegalReasoningResult,
    ReasoningMode,
    AnalysisPhase
)

# Subsumption analysis
from .subsumption_engine import (
    SubsumptionEngine,
    SubsumptionResult,
    SubsumptionType,
    RuleMatchStrength,
    LegalRule,
    FactRuleMatch
)

# Risk assessment
from .risk_assessor import (
    RiskAssessor,
    RiskAssessment,
    RiskFactor,
    OutcomePrediction,
    RiskLevel,
    RiskCategory,
    OutcomeType
)

# Conflict resolution
from .conflict_resolver import (
    ConflictResolver,
    LegalConflict,
    ResolutionResult,
    ConflictSource,
    ConflictType,
    ConflictSeverity,
    ResolutionStrategy
)

__all__ = [
    # Main engine
    'LegalReasoningEngine',
    'LegalReasoningResult',
    'ReasoningMode',
    'AnalysisPhase',
    
    # Subsumption
    'SubsumptionEngine',
    'SubsumptionResult',
    'SubsumptionType',
    'RuleMatchStrength',
    'LegalRule',
    'FactRuleMatch',
    
    # Risk assessment
    'RiskAssessor',
    'RiskAssessment',
    'RiskFactor',
    'OutcomePrediction',
    'RiskLevel',
    'RiskCategory',
    'OutcomeType',
    
    # Conflict resolution
    'ConflictResolver',
    'LegalConflict',
    'ResolutionResult',
    'ConflictSource',
    'ConflictType',
    'ConflictSeverity',
    'ResolutionStrategy'
]

# Package metadata
__version__ = "1.0.0"
__author__ = "JAILA AI-Agent Team"
__description__ = "Legal Reasoning Engine for AI-powered case analysis" 