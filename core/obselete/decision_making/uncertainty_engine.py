# Uncertainty Engine - Core uncertainty quantification for legal decisions
"""
Advanced uncertainty quantification engine for JAILA AI-Agent.
Calculates epistemic, aleatory, model, and evidence uncertainty.
"""

from typing import Dict, List, Optional, Tuple, Any, Union
import logging
import math
from datetime import datetime

from .uncertainty_types import (
    UncertaintyType, UncertaintySource, UncertaintyMeasurement,
    ConfidenceInterval, EvidenceQuality, UncertaintyContext,
    combine_uncertainties, calculate_confidence_interval
)

logger = logging.getLogger(__name__)

class UncertaintyCalculator:
    """Core calculations for uncertainty measurements"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Evidence quality mappings
        self.evidence_quality_weights = {
            EvidenceQuality.EXCELLENT: 0.05,    # Very low uncertainty
            EvidenceQuality.GOOD: 0.15,         # Low uncertainty
            EvidenceQuality.FAIR: 0.30,         # Moderate uncertainty
            EvidenceQuality.POOR: 0.50,         # High uncertainty
            EvidenceQuality.UNRELIABLE: 0.80    # Very high uncertainty
        }
        
        # Legal domain complexity factors
        self.domain_complexity = {
            "tax_law": 0.7,          # High complexity
            "contract_law": 0.5,     # Moderate complexity  
            "property_law": 0.4,     # Lower complexity
            "criminal_law": 0.8,     # Very high complexity
            "administrative_law": 0.6 # Moderate-high complexity
        }
    
    def calculate_epistemic_uncertainty(self, 
                                      facts: List[Dict[str, Any]],
                                      research_results: List[Dict[str, Any]],
                                      legal_rules: List[Dict[str, Any]]) -> Tuple[float, List[str]]:
        """Calculate epistemic uncertainty (knowledge gaps)"""
        uncertainties = []
        gaps = []
        
        # Fact completeness uncertainty
        if not facts:
            uncertainties.append(0.8)
            gaps.append("No facts available")
        else:
            fact_confidences = [fact.get('confidence', 0.5) for fact in facts]
            avg_fact_confidence = sum(fact_confidences) / len(fact_confidences)
            fact_uncertainty = 1.0 - avg_fact_confidence
            uncertainties.append(fact_uncertainty)
            
            if fact_uncertainty > 0.5:
                gaps.append("Low confidence in extracted facts")
        
        # Research completeness uncertainty
        if not research_results:
            uncertainties.append(0.7)
            gaps.append("No research results available")
        else:
            research_confidences = [res.get('confidence', 0.5) for res in research_results]
            avg_research_confidence = sum(research_confidences) / len(research_confidences)
            research_uncertainty = 1.0 - avg_research_confidence
            uncertainties.append(research_uncertainty)
            
            if research_uncertainty > 0.4:
                gaps.append("Limited research coverage")
        
        # Legal rule uncertainty
        if not legal_rules:
            uncertainties.append(0.9)
            gaps.append("No applicable legal rules identified")
        else:
            rule_coverage = min(1.0, len(legal_rules) / 3)  # Assume 3 rules is good coverage
            rule_uncertainty = 1.0 - rule_coverage
            uncertainties.append(rule_uncertainty)
            
            if rule_uncertainty > 0.6:
                gaps.append("Insufficient legal rule coverage")
        
        # Combine uncertainties
        combined = combine_uncertainties(uncertainties, method="quadrature")
        
        self.logger.debug(f"Epistemic uncertainty: {combined:.3f} from {len(uncertainties)} components")
        return combined, gaps

    def calculate_aleatory_uncertainty(self, 
                                     legal_domain: str,
                                     case_context: UncertaintyContext) -> Tuple[float, List[str]]:
        """Calculate aleatory uncertainty (inherent randomness)"""
        uncertainties = []
        sources = []
        
        # Domain-based inherent uncertainty
        domain_uncertainty = self.domain_complexity.get(legal_domain, 0.5)
        uncertainties.append(domain_uncertainty)
        sources.append(f"Inherent {legal_domain} complexity")
        
        # Regulatory environment uncertainty
        reg_uncertainty = 1.0 - case_context.regulatory_stability
        uncertainties.append(reg_uncertainty)
        if reg_uncertainty > 0.3:
            sources.append("Regulatory environment instability")
        
        # Precedent uncertainty
        precedent_uncertainty = 1.0 - case_context.precedent_clarity
        uncertainties.append(precedent_uncertainty)
        if precedent_uncertainty > 0.3:
            sources.append("Unclear legal precedents")
        
        # Combine uncertainties (aleatory tends to use maximum)
        combined = combine_uncertainties(uncertainties, method="maximum")
        
        self.logger.debug(f"Aleatory uncertainty: {combined:.3f}")
        return combined, sources

class UncertaintyEngine:
    """Main uncertainty quantification engine"""
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.logger = logging.getLogger(__name__)
        self.calculator = UncertaintyCalculator()
        
        # Uncertainty combination weights
        self.combination_weights = {
            'epistemic': 0.3,
            'aleatory': 0.2,
            'model': 0.25,
            'evidence': 0.25
        }
        
        if verbose:
            self.logger.info("Uncertainty Engine initialized")
    
    def quantify_uncertainty(self,
                           analysis_data: Dict[str, Any],
                           context: Optional[UncertaintyContext] = None) -> UncertaintyMeasurement:
        """Main method to quantify uncertainty in legal analysis"""
        self.logger.info("Starting comprehensive uncertainty quantification")
        
        # Set default context if none provided
        if context is None:
            context = UncertaintyContext(
                legal_domain="tax_law",
                case_complexity="moderate",
                stakes="medium",
                time_pressure="moderate",
                available_resources="adequate",
                regulatory_stability=0.8,
                precedent_clarity=0.7,
                fact_completeness=0.6
            )
        
        # Extract data components
        facts = analysis_data.get('facts', [])
        research_results = analysis_data.get('research_results', [])
        legal_rules = analysis_data.get('legal_rules', [])
        evidence_items = analysis_data.get('evidence_items', [])
        
        # Calculate individual uncertainty components
        epistemic_unc, epistemic_gaps = self.calculator.calculate_epistemic_uncertainty(
            facts, research_results, legal_rules
        )
        
        aleatory_unc, aleatory_sources = self.calculator.calculate_aleatory_uncertainty(
            context.legal_domain, context
        )
        
        # Simplified model and evidence uncertainties for initial implementation
        model_confidence = analysis_data.get('model_confidence', 0.7)
        model_unc = 1.0 - model_confidence
        
        evidence_unc = 0.25  # Base evidence uncertainty
        if evidence_items:
            evidence_confidences = [item.get('confidence', 0.5) for item in evidence_items]
            avg_evidence_conf = sum(evidence_confidences) / len(evidence_confidences)
            evidence_unc = 1.0 - avg_evidence_conf
        
        # Apply context adjustment
        context_factor = context.get_context_adjustment_factor()
        
        # Adjust uncertainties based on context
        epistemic_unc *= context_factor
        model_unc *= context_factor
        evidence_unc *= context_factor
        # Aleatory uncertainty is not adjusted (inherent)
        
        # Combine uncertainties using weighted combination
        weighted_uncertainties = [
            epistemic_unc * self.combination_weights['epistemic'],
            aleatory_unc * self.combination_weights['aleatory'],
            model_unc * self.combination_weights['model'],
            evidence_unc * self.combination_weights['evidence']
        ]
        
        combined_uncertainty = sum(weighted_uncertainties)
        combined_uncertainty = max(0.0, min(1.0, combined_uncertainty))
        
        # Calculate confidence interval
        confidence_interval = calculate_confidence_interval(
            point_estimate=1.0 - combined_uncertainty,
            uncertainty=combined_uncertainty,
            confidence_level=0.95
        )
        
        # Compile sources and recommendations
        all_sources = []
        all_recommendations = []
        
        # Add sources
        if epistemic_unc > 0.2:
            all_sources.extend([UncertaintySource.MISSING_FACTS, UncertaintySource.DATA_QUALITY])
        if aleatory_unc > 0.3:
            all_sources.extend([UncertaintySource.LEGAL_AMBIGUITY, UncertaintySource.INTERPRETATION_VARIANCE])
        if model_unc > 0.2:
            all_sources.extend([UncertaintySource.MODEL_LIMITATIONS])
        if evidence_unc > 0.3:
            all_sources.extend([UncertaintySource.CONFLICTING_EVIDENCE])
        
        # Add recommendations
        if epistemic_unc > 0.3:
            all_recommendations.extend([
                "Conduct additional fact-finding research",
                "Gather more comprehensive legal precedents"
            ])
        
        if evidence_unc > 0.4:
            all_recommendations.extend([
                "Verify evidence authenticity and reliability",
                "Seek additional corroborating evidence"
            ])
        
        # Generate explanation
        explanation = self._generate_explanation(
            epistemic_unc, aleatory_unc, model_unc, evidence_unc, combined_uncertainty
        )
        
        # Create uncertainty measurement
        measurement = UncertaintyMeasurement(
            epistemic_uncertainty=epistemic_unc,
            aleatory_uncertainty=aleatory_unc,
            model_uncertainty=model_unc,
            evidence_uncertainty=evidence_unc,
            combined_uncertainty=combined_uncertainty,
            confidence_interval=confidence_interval,
            explanation=explanation,
            sources=list(set(all_sources)),  # Remove duplicates
            recommendations=list(set(all_recommendations))[:5],  # Top 5 unique recommendations
            quality_score=self._assess_measurement_quality(analysis_data)
        )
        
        if self.verbose:
            self.logger.info(f"Uncertainty quantification completed: {combined_uncertainty:.1%} uncertainty")
        
        return measurement
    
    def _generate_explanation(self, epistemic: float, aleatory: float, 
                            model: float, evidence: float, combined: float) -> str:
        """Generate human-readable explanation of uncertainty"""
        
        reliability = "høj" if combined < 0.3 else "moderat" if combined < 0.6 else "lav"
        
        explanation = f"Samlet pålidelighed er {reliability} med {combined:.1%} usikkerhed. "
        
        # Identify dominant uncertainty sources
        uncertainties = [
            ("vidensgab", epistemic),
            ("iboende juridisk kompleksitet", aleatory),
            ("AI-model begrænsninger", model),
            ("evidenskvalitet", evidence)
        ]
        
        # Sort by magnitude
        uncertainties.sort(key=lambda x: x[1], reverse=True)
        
        # Describe top sources
        if uncertainties[0][1] > 0.3:
            explanation += f"Primær kilde til usikkerhed er {uncertainties[0][0]} ({uncertainties[0][1]:.1%}). "
        
        # Add actionability note
        if epistemic > aleatory:
            explanation += "Usikkerheden kan reduceres gennem yderligere research og dataindsamling."
        else:
            explanation += "En betydelig del af usikkerheden er iboende i det juridiske domæne."
        
        return explanation
    
    def _assess_measurement_quality(self, analysis_data: Dict[str, Any]) -> float:
        """Assess the quality of the uncertainty measurement itself"""
        
        quality_factors = []
        
        # Data availability quality
        facts_available = len(analysis_data.get('facts', []))
        research_available = len(analysis_data.get('research_results', []))
        
        data_quality = min(1.0, (facts_available + research_available) / 10)
        quality_factors.append(data_quality)
        
        # Analysis completeness quality
        has_subsumption = bool(analysis_data.get('subsumption_results'))
        has_evidence = bool(analysis_data.get('evidence_items'))
        has_legal_rules = bool(analysis_data.get('legal_rules'))
        
        completeness_quality = sum([has_subsumption, has_evidence, has_legal_rules]) / 3
        quality_factors.append(completeness_quality)
        
        # Model confidence quality
        model_conf = analysis_data.get('model_confidence', 0.5)
        quality_factors.append(model_conf)
        
        # Calculate overall quality
        overall_quality = sum(quality_factors) / len(quality_factors)
        
        return overall_quality

# Factory function
def create_uncertainty_engine(verbose: bool = False) -> UncertaintyEngine:
    """Factory function to create uncertainty engine"""
    return UncertaintyEngine(verbose=verbose) 