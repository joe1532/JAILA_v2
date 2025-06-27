# Uncertainty Types and Data Structures
"""
Comprehensive uncertainty classification and measurement for legal decision making.
Implements epistemic, aleatory, model, and evidence uncertainty types.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Union
from enum import Enum
import logging
from datetime import datetime
import math

logger = logging.getLogger(__name__)

class UncertaintyType(Enum):
    """Types of uncertainty in legal analysis"""
    EPISTEMIC = "epistemic"         # Knowledge gaps - reducible through research
    ALEATORY = "aleatory"           # Inherent randomness - irreducible 
    MODEL = "model"                 # AI model confidence limitations
    EVIDENCE = "evidence"           # Evidence quality and reliability
    PROCEDURAL = "procedural"       # Uncertainty in legal procedures
    INTERPRETATIVE = "interpretative"  # Legal interpretation ambiguity

class UncertaintySource(Enum):
    """Sources of uncertainty in legal analysis"""
    MISSING_FACTS = "missing_facts"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    LEGAL_AMBIGUITY = "legal_ambiguity"
    PRECEDENT_GAPS = "precedent_gaps"
    REGULATORY_CHANGES = "regulatory_changes"
    INTERPRETATION_VARIANCE = "interpretation_variance"
    MODEL_LIMITATIONS = "model_limitations"
    DATA_QUALITY = "data_quality"

class EvidenceQuality(Enum):
    """Quality assessment for legal evidence"""
    EXCELLENT = "excellent"     # Primary sources, verified facts
    GOOD = "good"              # Secondary sources, corroborated
    FAIR = "fair"              # Limited corroboration
    POOR = "poor"              # Unverified, single source
    UNRELIABLE = "unreliable"  # Contradicted or questionable

@dataclass
class ConfidenceInterval:
    """Statistical confidence interval for uncertainty measurements"""
    lower_bound: float
    upper_bound: float
    confidence_level: float  # e.g., 0.95 for 95% confidence
    
    def __post_init__(self):
        if self.lower_bound > self.upper_bound:
            raise ValueError("Lower bound cannot be greater than upper bound")
        if not 0 <= self.confidence_level <= 1:
            raise ValueError("Confidence level must be between 0 and 1")
    
    @property
    def width(self) -> float:
        """Width of the confidence interval"""
        return self.upper_bound - self.lower_bound
    
    @property
    def midpoint(self) -> float:
        """Midpoint of the confidence interval"""
        return (self.lower_bound + self.upper_bound) / 2

@dataclass
class UncertaintyMeasurement:
    """Comprehensive uncertainty measurement for legal decisions"""
    # Core uncertainty components (0-1 scale)
    epistemic_uncertainty: float        # Knowledge gaps
    aleatory_uncertainty: float         # Inherent randomness
    model_uncertainty: float            # AI model confidence
    evidence_uncertainty: float         # Evidence quality issues
    
    # Combined metrics
    combined_uncertainty: float         # Overall uncertainty score
    confidence_interval: ConfidenceInterval
    
    # Explanatory information
    explanation: str                    # Human-readable explanation
    sources: List[UncertaintySource]    # Sources of uncertainty
    recommendations: List[str]          # Recommendations to reduce uncertainty
    
    # Metadata
    measurement_timestamp: datetime = field(default_factory=datetime.now)
    measurement_method: str = "comprehensive_analysis"
    quality_score: float = 0.0          # Quality of uncertainty measurement itself
    
    def get_confidence_score(self) -> float:
        """Calculate confidence score (1 - uncertainty)"""
        return 1.0 - self.combined_uncertainty

@dataclass
class UncertaintyContext:
    """Context information for uncertainty analysis"""
    legal_domain: str                   # e.g., "tax_law", "contract_law"
    case_complexity: str                # "simple", "moderate", "complex"
    stakes: str                         # "low", "medium", "high"
    time_pressure: str                  # "none", "moderate", "urgent"
    available_resources: str            # "limited", "adequate", "extensive"
    
    # Environmental factors
    regulatory_stability: float         # 0-1: How stable is the regulatory environment
    precedent_clarity: float           # 0-1: How clear are legal precedents
    fact_completeness: float           # 0-1: How complete are the facts
    
    def get_context_adjustment_factor(self) -> float:
        """Calculate adjustment factor based on context (0.8-1.2)"""
        base_factor = 1.0
        
        # Adjust for complexity
        complexity_adjustments = {
            "simple": -0.1,
            "moderate": 0.0,
            "complex": 0.15
        }
        base_factor += complexity_adjustments.get(self.case_complexity, 0.0)
        
        # Clamp to reasonable range
        return max(0.8, min(1.2, base_factor))

# Utility functions
def combine_uncertainties(uncertainties: List[float], method: str = "quadrature") -> float:
    """Combine multiple uncertainty values using specified method"""
    if not uncertainties:
        return 0.0
    
    valid_uncertainties = [max(0.0, min(1.0, u)) for u in uncertainties if u is not None]
    
    if not valid_uncertainties:
        return 0.0
    
    if method == "quadrature":
        sum_of_squares = sum(u**2 for u in valid_uncertainties)
        return min(1.0, math.sqrt(sum_of_squares))
    elif method == "maximum":
        return max(valid_uncertainties)
    else:
        return sum(valid_uncertainties) / len(valid_uncertainties)

def calculate_confidence_interval(point_estimate: float, 
                                uncertainty: float,
                                confidence_level: float = 0.95) -> ConfidenceInterval:
    """Calculate confidence interval based on point estimate and uncertainty"""
    z_scores = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
    z_score = z_scores.get(confidence_level, 1.96)
    
    margin = z_score * uncertainty / 2
    
    lower_bound = max(0.0, point_estimate - margin)
    upper_bound = min(1.0, point_estimate + margin)
    
    return ConfidenceInterval(
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        confidence_level=confidence_level
    ) 