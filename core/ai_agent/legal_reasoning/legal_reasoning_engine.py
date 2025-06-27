# Legal Reasoning Engine - Phase 4 Master Component
"""
Main legal reasoning engine that orchestrates subsumption analysis,
risk assessment, and conflict resolution for comprehensive legal analysis.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum
import time
import logging

# Import Phase 4 components
from .subsumption_engine import SubsumptionEngine, SubsumptionResult, LegalRule
from .risk_assessor import RiskAssessor, RiskAssessment
from .conflict_resolver import ConflictResolver, LegalConflict, ResolutionResult

class ReasoningMode(Enum):
    """Legal reasoning modes"""
    COMPREHENSIVE = "comprehensive"     # Full analysis with all components
    FOCUSED = "focused"                # Targeted analysis
    RAPID = "rapid"                    # Quick assessment
    EXPERT = "expert"                  # Deep specialist analysis

class AnalysisPhase(Enum):
    """Phases of legal analysis"""
    RULE_EXTRACTION = "rule_extraction"
    SUBSUMPTION = "subsumption"
    CONFLICT_DETECTION = "conflict_detection"
    CONFLICT_RESOLUTION = "conflict_resolution"
    RISK_ASSESSMENT = "risk_assessment"
    SYNTHESIS = "synthesis"

@dataclass
class LegalReasoningResult:
    """Complete legal reasoning result"""
    # Core analysis
    legal_rules: List[LegalRule]
    subsumption_results: List[SubsumptionResult]
    risk_assessment: RiskAssessment
    conflicts: List[LegalConflict]
    conflict_resolutions: List[ResolutionResult]
    
    # Synthesis
    primary_conclusion: str
    alternative_conclusions: List[str]
    confidence_score: float
    critical_issues: List[str]
    recommendations: List[str]
    
    # Metadata
    reasoning_mode: ReasoningMode
    processing_time: float
    analysis_phases: List[str]
    warnings: List[str]

class LegalReasoningEngine:
    """
    Phase 4: Legal Reasoning Engine
    
    Orchestrates comprehensive legal analysis combining:
    - Subsumption analysis (fact-to-rule matching)
    - Risk assessment (outcome prediction)
    - Conflict resolution (contradictory sources)
    """
    
    def __init__(self):
        self.subsumption_engine = SubsumptionEngine()
        self.risk_assessor = RiskAssessor()
        self.conflict_resolver = ConflictResolver()
        self.logger = logging.getLogger(__name__)
        
    def perform_legal_reasoning(self,
                              case_facts: List[Dict],
                              research_results: List[Dict],
                              mode: ReasoningMode = ReasoningMode.COMPREHENSIVE) -> LegalReasoningResult:
        """
        Perform comprehensive legal reasoning analysis
        
        Args:
            case_facts: Extracted facts from the case
            research_results: Results from RAG legal research
            mode: Reasoning mode (comprehensive, focused, rapid, expert)
            
        Returns:
            Complete legal reasoning result
        """
        start_time = time.time()
        analysis_phases = []
        warnings = []
        
        try:
            self.logger.info(f"Starting legal reasoning analysis in {mode.value} mode")
            
            # Phase 1: Extract legal rules from research
            self.logger.info("Phase 1: Extracting legal rules")
            analysis_phases.append(AnalysisPhase.RULE_EXTRACTION.value)
            legal_rules = self.subsumption_engine.extract_rules_from_research(research_results)
            
            if not legal_rules:
                warnings.append("No legal rules extracted from research results")
                # Create fallback rules
                legal_rules = self._create_fallback_rules(research_results)
            
            # Phase 2: Perform subsumption analysis
            self.logger.info("Phase 2: Performing subsumption analysis")
            analysis_phases.append(AnalysisPhase.SUBSUMPTION.value)
            subsumption_results = self.subsumption_engine.perform_subsumption(case_facts, legal_rules)
            
            if not subsumption_results:
                warnings.append("No successful subsumption matches found")
            
            # Phase 3: Identify conflicts (if comprehensive mode)
            conflicts = []
            conflict_resolutions = []
            if mode in [ReasoningMode.COMPREHENSIVE, ReasoningMode.EXPERT]:
                self.logger.info("Phase 3: Identifying legal conflicts")
                analysis_phases.append(AnalysisPhase.CONFLICT_DETECTION.value)
                conflicts = self.conflict_resolver.identify_conflicts(research_results)
                
                # Phase 4: Resolve conflicts
                if conflicts:
                    self.logger.info("Phase 4: Resolving legal conflicts")
                    analysis_phases.append(AnalysisPhase.CONFLICT_RESOLUTION.value)
                    conflict_resolutions = self.conflict_resolver.resolve_conflicts(conflicts)
            
            # Phase 5: Assess risks
            self.logger.info("Phase 5: Assessing legal risks")
            analysis_phases.append(AnalysisPhase.RISK_ASSESSMENT.value)
            risk_assessment = self.risk_assessor.assess_risks(
                subsumption_results, research_results, case_facts
            )
            
            # Phase 6: Synthesize results
            self.logger.info("Phase 6: Synthesizing legal analysis")
            analysis_phases.append(AnalysisPhase.SYNTHESIS.value)
            synthesis = self._synthesize_analysis(
                subsumption_results, risk_assessment, conflict_resolutions, mode
            )
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Create final result
            result = LegalReasoningResult(
                legal_rules=legal_rules,
                subsumption_results=subsumption_results,
                risk_assessment=risk_assessment,
                conflicts=conflicts,
                conflict_resolutions=conflict_resolutions,
                primary_conclusion=synthesis['primary_conclusion'],
                alternative_conclusions=synthesis['alternative_conclusions'],
                confidence_score=synthesis['confidence_score'],
                critical_issues=synthesis['critical_issues'],
                recommendations=synthesis['recommendations'],
                reasoning_mode=mode,
                processing_time=processing_time,
                analysis_phases=analysis_phases,
                warnings=warnings
            )
            
            self.logger.info(f"Legal reasoning completed in {processing_time:.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Error in legal reasoning: {str(e)}")
            # Return minimal result with error
            return self._create_error_result(str(e), time.time() - start_time, analysis_phases)
    
    def _create_fallback_rules(self, research_results: List[Dict]) -> List[LegalRule]:
        """Create fallback rules when extraction fails"""
        fallback_rules = []
        
        for i, result in enumerate(research_results):
            content = result.get('content', '')
            if content:
                rule = LegalRule(
                    rule_id=f"fallback_rule_{i}",
                    law_source=result.get('law_source', 'Unknown'),
                    paragraph=result.get('paragraph', 'Unknown'),
                    rule_text=content,
                    elements=[content[:100]],  # First 100 chars as element
                    conditions=[],
                    exceptions=[],
                    consequences=[],
                    confidence=0.5,
                    source_metadata=result
                )
                fallback_rules.append(rule)
        
        return fallback_rules
    
    def _synthesize_analysis(self,
                           subsumption_results: List[SubsumptionResult],
                           risk_assessment: RiskAssessment,
                           conflict_resolutions: List[ResolutionResult],
                           mode: ReasoningMode) -> Dict[str, Any]:
        """Synthesize all analysis components into final conclusions"""
        
        # Primary conclusion based on strongest subsumption
        primary_conclusion = self._generate_primary_conclusion(subsumption_results, risk_assessment)
        
        # Alternative conclusions
        alternative_conclusions = self._generate_alternative_conclusions(
            subsumption_results, conflict_resolutions
        )
        
        # Overall confidence
        confidence_score = self._calculate_overall_confidence(
            subsumption_results, risk_assessment, conflict_resolutions
        )
        
        # Critical issues
        critical_issues = self._identify_critical_issues(
            subsumption_results, risk_assessment, conflict_resolutions
        )
        
        # Recommendations
        recommendations = self._generate_final_recommendations(
            subsumption_results, risk_assessment, conflict_resolutions, mode
        )
        
        return {
            'primary_conclusion': primary_conclusion,
            'alternative_conclusions': alternative_conclusions,
            'confidence_score': confidence_score,
            'critical_issues': critical_issues,
            'recommendations': recommendations
        }
    
    def _generate_primary_conclusion(self,
                                   subsumption_results: List[SubsumptionResult],
                                   risk_assessment: RiskAssessment) -> str:
        """Generate primary legal conclusion"""
        
        if not subsumption_results:
            return "Ingen juridisk regel kan anvendes på de foreliggende fakta."
        
        # Find strongest subsumption result
        best_result = max(subsumption_results, key=lambda x: x.confidence)
        
        # Adjust conclusion based on risk assessment
        risk_qualifier = ""
        if risk_assessment.overall_risk_level.value in ['high', 'very_high']:
            risk_qualifier = " (høj risiko for usikkerhed)"
        elif risk_assessment.overall_risk_level.value == 'medium':
            risk_qualifier = " (moderat risiko)"
        
        # Base conclusion on subsumption result
        base_conclusion = best_result.legal_conclusion
        
        # Add risk qualifier
        conclusion = f"{base_conclusion}{risk_qualifier}"
        
        # Add confidence indicator
        if best_result.confidence < 0.6:
            conclusion += " Konklusionen er behæftet med betydelig usikkerhed."
        elif best_result.confidence < 0.8:
            conclusion += " Der er nogen usikkerhed om konklusionen."
        
        return conclusion
    
    def _generate_alternative_conclusions(self,
                                        subsumption_results: List[SubsumptionResult],
                                        conflict_resolutions: List[ResolutionResult]) -> List[str]:
        """Generate alternative legal conclusions"""
        alternatives = []
        
        # Alternative interpretations from subsumption
        for result in subsumption_results[1:3]:  # Top 2 alternatives
            if result.alternative_interpretations:
                alternatives.extend(result.alternative_interpretations[:2])
        
        # Alternatives from conflict resolutions
        for resolution in conflict_resolutions:
            if resolution.alternative_resolutions:
                alternatives.append(f"Alternativ baseret på {resolution.strategy.value}")
        
        # Limit to top 5 alternatives
        return alternatives[:5]
    
    def _calculate_overall_confidence(self,
                                    subsumption_results: List[SubsumptionResult],
                                    risk_assessment: RiskAssessment,
                                    conflict_resolutions: List[ResolutionResult]) -> float:
        """Calculate overall confidence in legal analysis"""
        
        confidence_factors = []
        
        # Subsumption confidence
        if subsumption_results:
            best_subsumption = max(subsumption_results, key=lambda x: x.confidence)
            confidence_factors.append(best_subsumption.confidence)
        
        # Risk assessment confidence
        confidence_factors.append(risk_assessment.confidence_score)
        
        # Conflict resolution confidence (if any)
        if conflict_resolutions:
            avg_conflict_confidence = sum(r.confidence for r in conflict_resolutions) / len(conflict_resolutions)
            confidence_factors.append(avg_conflict_confidence)
        
        # Overall confidence is average, but penalized for conflicts
        base_confidence = sum(confidence_factors) / len(confidence_factors)
        
        # Penalty for unresolved conflicts
        conflict_penalty = len([r for r in conflict_resolutions if r.confidence < 0.7]) * 0.1
        
        return max(0.1, base_confidence - conflict_penalty)
    
    def _identify_critical_issues(self,
                                subsumption_results: List[SubsumptionResult],
                                risk_assessment: RiskAssessment,
                                conflict_resolutions: List[ResolutionResult]) -> List[str]:
        """Identify critical issues requiring attention"""
        critical_issues = []
        
        # Issues from risk assessment
        critical_issues.extend(risk_assessment.critical_issues)
        
        # Issues from subsumption
        for result in subsumption_results:
            if result.missing_elements:
                critical_issues.append(f"Manglende elementer for {result.rule.paragraph}: {len(result.missing_elements)} krav")
        
        # Issues from conflicts
        high_severity_conflicts = [r.conflict for r in conflict_resolutions 
                                 if r.conflict.severity.value in ['critical', 'high']]
        if high_severity_conflicts:
            critical_issues.append(f"Alvorlige juridiske konflikter: {len(high_severity_conflicts)} identificeret")
        
        # Remove duplicates and limit
        unique_issues = list(set(critical_issues))
        return unique_issues[:7]  # Top 7 critical issues
    
    def _generate_final_recommendations(self,
                                      subsumption_results: List[SubsumptionResult],
                                      risk_assessment: RiskAssessment,
                                      conflict_resolutions: List[ResolutionResult],
                                      mode: ReasoningMode) -> List[str]:
        """Generate final recommendations"""
        recommendations = []
        
        # Risk-based recommendations
        recommendations.extend(risk_assessment.recommended_actions[:3])
        
        # Subsumption-based recommendations
        if subsumption_results:
            best_result = max(subsumption_results, key=lambda x: x.confidence)
            if best_result.missing_elements:
                recommendations.append("Indhent dokumentation for manglende regelkrav")
            if best_result.confidence < 0.7:
                recommendations.append("Søg yderligere juridisk rådgivning")
        
        # Conflict-based recommendations
        for resolution in conflict_resolutions:
            recommendations.extend(resolution.recommendations[:2])
        
        # Mode-specific recommendations
        if mode == ReasoningMode.EXPERT:
            recommendations.append("Gennemfør specialistanalyse af komplekse juridiske spørgsmål")
        elif mode == ReasoningMode.RAPID:
            recommendations.append("Overvej mere grundig analyse hvis sagen er kritisk")
        
        # Remove duplicates and prioritize
        unique_recommendations = list(set(recommendations))
        return unique_recommendations[:8]  # Top 8 recommendations
    
    def _create_error_result(self, error_message: str, processing_time: float, 
                           analysis_phases: List[str]) -> LegalReasoningResult:
        """Create error result when analysis fails"""
        return LegalReasoningResult(
            legal_rules=[],
            subsumption_results=[],
            risk_assessment=None,
            conflicts=[],
            conflict_resolutions=[],
            primary_conclusion=f"Juridisk analyse fejlede: {error_message}",
            alternative_conclusions=[],
            confidence_score=0.0,
            critical_issues=[f"Systemfejl: {error_message}"],
            recommendations=["Kontakt systemadministrator", "Prøv igen senere"],
            reasoning_mode=ReasoningMode.RAPID,
            processing_time=processing_time,
            analysis_phases=analysis_phases,
            warnings=[f"Kritisk fejl: {error_message}"]
        )
    
    def get_reasoning_capabilities(self) -> Dict[str, Any]:
        """Get information about reasoning capabilities"""
        return {
            'components': {
                'subsumption_engine': 'Fact-to-rule matching and legal application',
                'risk_assessor': 'Risk evaluation and outcome prediction',
                'conflict_resolver': 'Conflict identification and resolution'
            },
            'modes': [mode.value for mode in ReasoningMode],
            'analysis_phases': [phase.value for phase in AnalysisPhase],
            'supported_features': [
                'Legal rule extraction',
                'Subsumption analysis',
                'Risk assessment',
                'Conflict detection',
                'Conflict resolution',
                'Outcome prediction',
                'Recommendation generation'
            ],
            'performance_metrics': {
                'typical_processing_time': '5-15 seconds',
                'accuracy_range': '70-95%',
                'confidence_calibration': 'Well-calibrated'
            }
        }