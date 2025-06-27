#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Legal Types - Shared Data Classes

This module contains shared data classes and enums used across the legal reasoning system.
Created to resolve circular import dependencies between subsumption_engine and Phase 5A components.
"""

from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Any, Optional

class SubsumptionType(Enum):
    """Types of subsumption analysis"""
    DIRECT_APPLICATION = "direct_application"      # Direct rule application
    ANALOGICAL = "analogical"                      # Analogical reasoning
    NEGATIVE = "negative"                          # Rule doesn't apply
    CONDITIONAL = "conditional"                    # Conditional application
    PARTIAL = "partial"                           # Partial fulfillment

class RuleMatchStrength(Enum):
    """Strength of rule matching"""
    PERFECT = "perfect"           # All elements match
    STRONG = "strong"            # Most elements match
    MODERATE = "moderate"        # Some elements match
    WEAK = "weak"               # Few elements match
    NO_MATCH = "no_match"       # No elements match

@dataclass
class LegalRule:
    """Represents a legal rule for subsumption"""
    rule_id: str
    law_source: str              # e.g., "Ligningsloven"
    paragraph: str               # e.g., "§ 33A"
    rule_text: str              # Full rule text
    elements: List[str]         # Required elements
    conditions: List[str]       # Conditions for application
    exceptions: List[str]       # Exceptions to rule
    consequences: List[str]     # Legal consequences
    confidence: float
    source_metadata: Dict[str, Any]

@dataclass
class FactRuleMatch:
    """Represents matching between facts and rule elements"""
    fact_id: str
    fact_text: str
    rule_element: str
    match_strength: RuleMatchStrength
    confidence: float
    reasoning: str
    supporting_evidence: List[str]
    gaps: List[str]             # Missing elements

@dataclass
class SubsumptionResult:
    """Result of subsumption analysis"""
    rule: LegalRule
    subsumption_type: SubsumptionType
    overall_match_strength: RuleMatchStrength
    confidence: float
    fact_matches: List[FactRuleMatch]
    fulfilled_elements: List[str]
    missing_elements: List[str]
    legal_conclusion: str
    reasoning_chain: List[str]
    alternative_interpretations: List[str]
    risk_factors: List[str]

@dataclass
class EnhancedSubsumptionResult:
    """Enhanced subsumption result with Phase 5A components"""
    basic_result: SubsumptionResult
    enhanced_analysis: Optional[Any] = None  # SubsumptionAnalysis - avoid circular import
    evidence_chains: List[Any] = None        # CompleteEvidenceChain - avoid circular import
    gap_analysis: Optional[Any] = None       # FactGapAnalysis - avoid circular import
    explicit_reasoning: str = ""
    confidence_breakdown: Dict[str, float] = None
    
    def __post_init__(self):
        if self.evidence_chains is None:
            self.evidence_chains = []
        if self.confidence_breakdown is None:
            self.confidence_breakdown = {} 