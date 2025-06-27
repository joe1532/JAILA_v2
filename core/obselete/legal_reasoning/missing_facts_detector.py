# Missing Facts Detector - Phase 5A Implementation
"""
Missing Facts Detector for systematic gap identification in legal analysis.
Detects missing facts required for complete rule application.

Part of Phase 5A: Critical Subsumption implementation - Day 5.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any, Set
from enum import Enum
import re
import logging
from datetime import datetime

# Import from existing modules
from .subsumption_matcher import LegalFact, RuleCondition, ConditionType
from .legal_types import LegalRule

class FactGapType(Enum):
    """Types of missing fact gaps"""
    MANDATORY_ELEMENT = "mandatory_element"       # Required rule element missing
    SUPPORTING_EVIDENCE = "supporting_evidence"   # Additional evidence needed
    TEMPORAL_INFORMATION = "temporal_information" # Time-related facts missing
    QUANTITATIVE_DATA = "quantitative_data"      # Numerical facts missing
    PROCEDURAL_REQUIREMENT = "procedural_requirement"  # Process facts missing
    CONTEXTUAL_INFORMATION = "contextual_information"  # Background facts missing

class GapSeverity(Enum):
    """Severity of missing fact gaps"""
    CRITICAL = "critical"        # Cannot proceed without this fact
    HIGH = "high"               # Significantly weakens analysis
    MEDIUM = "medium"           # Moderately important
    LOW = "low"                # Minor enhancement
    INFORMATIONAL = "informational"  # Nice to have

class FactImportance(Enum):
    """Importance level of missing facts"""
    CRITICAL = "CRITICAL"           # Essential for legal determination
    HIGH = "HIGH"                  # Important for strong case
    MEDIUM = "MEDIUM"              # Helpful for complete analysis
    LOW = "LOW"                    # Nice to have but not essential

class FactCategory(Enum):
    """Categories of legal facts"""
    PERSONAL_INFO = "PERSONAL_INFO"         # Person identification, status
    TEMPORAL = "TEMPORAL"                   # Dates, periods, timing
    FINANCIAL = "FINANCIAL"                 # Amounts, transactions, values
    JURISDICTIONAL = "JURISDICTIONAL"       # Location, residence, domicile
    PROCEDURAL = "PROCEDURAL"               # Process steps, notifications
    SUBSTANTIVE = "SUBSTANTIVE"             # Core legal requirements
    EVIDENTIAL = "EVIDENTIAL"               # Supporting documentation

class QuestionType(Enum):
    """Types of follow-up questions"""
    YES_NO = "YES_NO"                      # Binary questions
    MULTIPLE_CHOICE = "MULTIPLE_CHOICE"     # Selection from options
    NUMERIC = "NUMERIC"                     # Numerical input
    DATE = "DATE"                          # Date input
    TEXT = "TEXT"                          # Free text input
    DOCUMENT = "DOCUMENT"                   # Document upload

@dataclass
class MissingFact:
    """Represents a missing fact in legal analysis"""
    fact_id: str
    description: str
    gap_type: FactGapType
    severity: GapSeverity
    related_rule: str
    related_condition: str
    impact_on_analysis: str
    suggested_questions: List[str]
    legal_importance: float
    confidence_impact: float
    alternative_sources: List[str]
    metadata: Dict[str, Any]
    
    # Follow-up question details
    question_text: str = ""
    question_type: QuestionType = QuestionType.TEXT
    question_options: List[str] = field(default_factory=list)
    
    # Context
    identified_at: datetime = field(default_factory=datetime.now)
    rule_context: str = ""

@dataclass
class FactGapAnalysis:
    """Complete analysis of missing facts"""
    analysis_id: str
    case_title: str
    legal_domain: str
    missing_facts: List[MissingFact]
    critical_gaps: List[MissingFact]
    recommended_priority: List[str]  # Fact IDs in priority order
    overall_completeness: float  # 0-1 scale
    confidence_impact: float  # How gaps affect confidence
    next_steps: List[str]
    created_at: datetime = field(default_factory=datetime.now)

@dataclass
class PrioritizedFact:
    """Missing fact with priority scoring"""
    missing_fact: MissingFact
    priority_score: float
    urgency_level: str
    collection_difficulty: str
    expected_impact: float
    suggested_timeline: str

class MissingFactsDetector:
    """
    Detect missing facts required for complete legal analysis.
    
    Implements the core Phase 5A requirement:
    "Systematisk identifikation: Vi mangler info om Z for at anvende regel Y"
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.fact_patterns = self._load_fact_patterns()
        self.legal_requirements = self._load_legal_requirements()
        self.question_templates = self._load_question_templates()
    
    def _load_fact_patterns(self) -> Dict[str, List[str]]:
        """Load patterns for identifying required facts"""
        return {
            'person_facts': [
                'alder', 'nationalitet', 'bopæl', 'hjemsted', 'status',
                'civilstand', 'erhverv', 'indkomst'
            ],
            'temporal_facts': [
                'startdato', 'slutdato', 'varighed', 'tidspunkt', 'periode',
                'ophør', 'indtræden', 'frist'
            ],
            'financial_facts': [
                'beløb', 'værdi', 'pris', 'omkostning', 'indtægt', 'udgift',
                'skat', 'fradrag', 'tillæg'
            ],
            'procedural_facts': [
                'ansøgning', 'godkendelse', 'tilladelse', 'anmeldelse',
                'registrering', 'dokumentation'
            ],
            'contextual_facts': [
                'formål', 'baggrund', 'årsag', 'konsekvens', 'sammenhæng',
                'omstændigheder'
            ]
        }
    
    def _load_legal_requirements(self) -> Dict[str, Dict[str, List[str]]]:
        """Load legal requirements for different rule types"""
        return {
            'skattepligt': {
                'mandatory': ['person/selskab', 'bopæl/hjemsted', 'indkomst'],
                'temporal': ['skatteår', 'ophørstidspunkt'],
                'procedural': ['angivelse', 'betalingsfrister']
            },
            'fradrag': {
                'mandatory': ['beløb', 'formål', 'dokumentation'],
                'temporal': ['indkomstår', 'betalingsdato'],
                'procedural': ['angivelse i selvangivelse']
            },
            'udlandslempelse': {
                'mandatory': ['udenlandsk indkomst', 'udenlandsk skat', 'dobbeltbeskatningsaftale'],
                'temporal': ['indkomstperiode', 'skattebetalingstidspunkt'],
                'procedural': ['ansøgning', 'dokumentation fra udland']
            }
        }
    
    def _load_question_templates(self) -> Dict[str, List[str]]:
        """Load question templates for fact gathering"""
        return {
            'person_questions': [
                "Hvad er {person}s alder på tidspunktet for {handling}?",
                "Hvor har {person} bopæl på tidspunktet for {begivenhed}?",
                "Hvad er {person}s civilstand og erhverv?"
            ],
            'temporal_questions': [
                "Hvornår startede {begivenhed}?",
                "Hvornår ophørte {tilstand}?",
                "Hvor længe varede {periode}?",
                "Hvad er fristen for {handling}?"
            ],
            'financial_questions': [
                "Hvad er det præcise beløb for {post}?",
                "Hvordan er {beløb} beregnet?",
                "Er der dokumentation for {udgift}?"
            ],
            'procedural_questions': [
                "Er {handling} anmeldt til myndighederne?",
                "Foreligger der godkendelse af {aktivitet}?",
                "Er alle formkrav overholdt for {procedure}?"
            ]
        }
    
    def identify_missing_facts(self, available_facts: List[LegalFact], 
                             required_rule_conditions: List[RuleCondition]) -> FactGapAnalysis:
        """
        Systematisk identifikation af manglende fakta
        
        Args:
            available_facts: Facts extracted from documents
            required_rule_conditions: Conditions required by applicable rules
            
        Returns:
            Complete analysis of missing facts with priorities
        """
        self.logger.info(f"Analyzing {len(available_facts)} facts against {len(required_rule_conditions)} conditions")
        
        analysis_id = f"gap_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        missing_facts = []
        
        # Analyze each rule condition for gaps
        for condition in required_rule_conditions:
            condition_gaps = self._analyze_condition_gaps(available_facts, condition)
            missing_facts.extend(condition_gaps)
        
        # Analyze cross-condition dependencies
        dependency_gaps = self._analyze_dependency_gaps(available_facts, required_rule_conditions)
        missing_facts.extend(dependency_gaps)
        
        # Generate gap summary
        gap_summary = self._generate_gap_summary(missing_facts)
        
        # Generate prioritized questions
        prioritized_questions = self._generate_prioritized_questions(missing_facts)
        
        # Calculate confidence impacts
        confidence_without_gaps = self._calculate_current_confidence(available_facts, required_rule_conditions)
        estimated_confidence_with_gaps = self._estimate_confidence_with_gaps(missing_facts, confidence_without_gaps)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(missing_facts, gap_summary)
        
        analysis = FactGapAnalysis(
            analysis_id=analysis_id,
            case_title="Unknown Case",
            legal_domain="skatteret",
            missing_facts=missing_facts,
            critical_gaps=[],
            recommended_priority=[],
            overall_completeness=0.0,
            confidence_impact=0.0,
            next_steps=recommendations
        )
        
        self.logger.info(f"Identified {len(missing_facts)} missing facts with {confidence_without_gaps:.2f} current confidence")
        return analysis
    
    def _analyze_condition_gaps(self, available_facts: List[LegalFact], 
                              condition: RuleCondition) -> List[MissingFact]:
        """Analyze gaps for a specific rule condition"""
        gaps = []
        
        # Check if condition has adequate factual support
        supporting_facts = [f for f in available_facts 
                          if self._fact_supports_condition(f, condition)]
        
        if not supporting_facts and condition.condition_type == ConditionType.MANDATORY:
            # Critical gap - no supporting facts for mandatory condition
            gap = MissingFact(
                fact_id=f"gap_{condition.condition_id}",
                description=f"Ingen fakta fundet for betingelse: {condition.condition_text}",
                gap_type=FactGapType.MANDATORY_ELEMENT,
                severity=GapSeverity.CRITICAL,
                related_rule=condition.condition_id,
                related_condition=condition.condition_text,
                impact_on_analysis="Kan ikke anvende regel uden denne information",
                suggested_questions=self._generate_condition_questions(condition),
                legal_importance=0.9,
                confidence_impact=0.8,
                alternative_sources=self._suggest_alternative_sources(condition),
                metadata={"condition_type": condition.condition_type.value}
            )
            gaps.append(gap)
        
        elif supporting_facts:
            # Check quality of supporting facts
            weak_support_gaps = self._analyze_weak_support(supporting_facts, condition)
            gaps.extend(weak_support_gaps)
        
        # Check for missing sub-elements
        sub_element_gaps = self._analyze_sub_element_gaps(available_facts, condition)
        gaps.extend(sub_element_gaps)
        
        return gaps
    
    def _fact_supports_condition(self, fact: LegalFact, condition: RuleCondition) -> bool:
        """Check if a fact supports a specific condition"""
        fact_text_lower = fact.content.lower()
        condition_text_lower = condition.condition_text.lower()
        
        # Direct text match
        if any(req_fact.lower() in fact_text_lower for req_fact in condition.required_facts):
            return True
        
        # Legal concept match
        if any(concept.lower() in fact_text_lower for concept in condition.legal_concepts):
            return True
        
        # Semantic similarity (simplified)
        common_words = set(fact_text_lower.split()) & set(condition_text_lower.split())
        return len(common_words) >= 2
    
    def _analyze_weak_support(self, supporting_facts: List[LegalFact], 
                            condition: RuleCondition) -> List[MissingFact]:
        """Analyze weak or insufficient support for a condition"""
        gaps = []
        
        for fact in supporting_facts:
            if fact.confidence < 0.7:
                gap = MissingFact(
                    fact_id=f"weak_support_{fact.source_location.document_name}",
                    description=f"Svag dokumentation for: {condition.condition_text}",
                    gap_type=FactGapType.SUPPORTING_EVIDENCE,
                    severity=GapSeverity.HIGH,
                    related_rule=condition.condition_id,
                    related_condition=condition.condition_text,
                    impact_on_analysis=f"Lav tillid ({fact.confidence:.2f}) påvirker regelanvendelse",
                    suggested_questions=[f"Kan du give yderligere dokumentation for: {condition.condition_text}?"],
                    legal_importance=0.7,
                    confidence_impact=0.3,
                    alternative_sources=["Officielle dokumenter", "Tredjeparts bekræftelse"],
                    metadata={"weak_fact_confidence": fact.confidence}
                )
                gaps.append(gap)
        
        return gaps
    
    def _analyze_sub_element_gaps(self, available_facts: List[LegalFact], 
                                condition: RuleCondition) -> List[MissingFact]:
        """Analyze missing sub-elements within a condition"""
        gaps = []
        
        # Example: For "bopæl i Danmark" condition, check for specific sub-elements
        if 'bopæl' in condition.condition_text.lower():
            required_sub_elements = ['adresse', 'varighed', 'tilknytning']
            covered_elements = set()
            
            for fact in available_facts:
                for element in required_sub_elements:
                    if element in fact.content.lower():
                        covered_elements.add(element)
            
            missing_elements = set(required_sub_elements) - covered_elements
            
            for missing in missing_elements:
                gap = MissingFact(
                    fact_id=f"sub_element_{missing}_{condition.condition_id}",
                    description=f"Mangler detalje om {missing} for {condition.condition_text}",
                    gap_type=FactGapType.CONTEXTUAL_INFORMATION,
                    severity=GapSeverity.MEDIUM,
                    related_rule=condition.condition_id,
                    related_condition=condition.condition_text,
                    impact_on_analysis=f"Ufuldstændig forståelse af {condition.condition_text}",
                    suggested_questions=[f"Hvad er detaljer om {missing} i relation til {condition.condition_text}?"],
                    legal_importance=0.5,
                    confidence_impact=0.2,
                    alternative_sources=["Detaljeret dokumentation", "Supplerende forklaringer"],
                    metadata={"sub_element": missing}
                )
                gaps.append(gap)
        
        return gaps
    
    def _analyze_dependency_gaps(self, available_facts: List[LegalFact], 
                               conditions: List[RuleCondition]) -> List[MissingFact]:
        """Analyze gaps in cross-condition dependencies"""
        gaps = []
        
        # Check for temporal dependencies
        temporal_conditions = [c for c in conditions if any(term in c.condition_text.lower() 
                                                          for term in ['når', 'hvis', 'ophør', 'start'])]
        
        for condition in temporal_conditions:
            temporal_gap = self._check_temporal_gaps(available_facts, condition)
            if temporal_gap:
                gaps.append(temporal_gap)
        
        return gaps
    
    def _check_temporal_gaps(self, available_facts: List[LegalFact], 
                           condition: RuleCondition) -> Optional[MissingFact]:
        """Check for missing temporal information"""
        temporal_indicators = ['dato', 'tidspunkt', 'periode', 'start', 'ophør', 'varighed']
        
        has_temporal_info = any(
            any(indicator in fact.content.lower() for indicator in temporal_indicators)
            for fact in available_facts
        )
        
        if not has_temporal_info and 'ophør' in condition.condition_text.lower():
            return MissingFact(
                fact_id=f"temporal_gap_{condition.condition_id}",
                description="Mangler præcise tidspunkter for ophør af tilstand",
                gap_type=FactGapType.TEMPORAL_INFORMATION,
                severity=GapSeverity.HIGH,
                related_rule=condition.condition_id,
                related_condition=condition.condition_text,
                impact_on_analysis="Kan ikke vurdere temporale aspekter af regelanvendelse",
                suggested_questions=[
                    "Hvornår præcist ophører den relevante tilstand?",
                    "Er der specifikke datoer eller frister?"
                ],
                legal_importance=0.8,
                confidence_impact=0.4,
                alternative_sources=["Officielle registre", "Daterede dokumenter"],
                metadata={"temporal_type": "cessation"}
            )
        
        return None
    
    def _generate_condition_questions(self, condition: RuleCondition) -> List[str]:
        """Generate specific questions for missing condition facts"""
        questions = []
        
        # Use templates based on condition type
        if any(term in condition.condition_text.lower() for term in ['person', 'individ']):
            questions.extend([
                f"Hvem er den relevante person for {condition.condition_text}?",
                f"Hvad er personens status i relation til {condition.condition_text}?"
            ])
        
        if any(term in condition.condition_text.lower() for term in ['bopæl', 'hjemsted']):
            questions.extend([
                f"Hvor er bopælen/hjemstedet præcist?",
                f"Hvor længe har personen haft bopæl der?",
                f"Er der dokumentation for bopælen?"
            ])
        
        # Generic fallback
        if not questions:
            questions.append(f"Kan du give mere information om: {condition.condition_text}?")
        
        return questions
    
    def _suggest_alternative_sources(self, condition: RuleCondition) -> List[str]:
        """Suggest alternative sources for missing information"""
        sources = ["Supplerende dokumentation", "Ekspertudtalelse"]
        
        if 'bopæl' in condition.condition_text.lower():
            sources.extend(["Folkeregister", "Lejekontrakt", "Ejendomsregistrering"])
        
        if 'indkomst' in condition.condition_text.lower():
            sources.extend(["Årsopgørelse", "Lønsedler", "Kontoudtog"])
        
        return sources
    
    def _generate_gap_summary(self, missing_facts: List[MissingFact]) -> Dict[str, Any]:
        """Generate summary of missing facts"""
        if not missing_facts:
            return {
                'total_gaps': 0,
                'by_severity': {},
                'by_type': {},
                'critical_count': 0,
                'average_impact': 0.0
            }
        
        severity_counts = {}
        type_counts = {}
        
        for fact in missing_facts:
            # Count by severity
            severity = fact.severity.value
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
            
            # Count by type
            gap_type = fact.gap_type.value
            type_counts[gap_type] = type_counts.get(gap_type, 0) + 1
        
        critical_count = severity_counts.get('critical', 0)
        average_impact = sum(fact.confidence_impact for fact in missing_facts) / len(missing_facts)
        
        return {
            'total_gaps': len(missing_facts),
            'by_severity': severity_counts,
            'by_type': type_counts,
            'critical_count': critical_count,
            'average_impact': average_impact
        }
    
    def _generate_prioritized_questions(self, missing_facts: List[MissingFact]) -> List[str]:
        """Generate prioritized list of questions for fact gathering"""
        # Sort by severity and impact
        sorted_facts = sorted(missing_facts, 
                            key=lambda f: (f.severity.value == 'critical', f.legal_importance), 
                            reverse=True)
        
        questions = []
        for fact in sorted_facts[:10]:  # Top 10 most important
            questions.extend(fact.suggested_questions)
        
        return questions
    
    def _calculate_current_confidence(self, available_facts: List[LegalFact], 
                                    conditions: List[RuleCondition]) -> float:
        """Calculate current confidence based on available facts"""
        if not conditions:
            return 0.0
        
        total_confidence = 0.0
        for condition in conditions:
            supporting_facts = [f for f in available_facts 
                              if self._fact_supports_condition(f, condition)]
            
            if supporting_facts:
                condition_confidence = max(fact.confidence for fact in supporting_facts)
            else:
                condition_confidence = 0.0
            
            total_confidence += condition_confidence
        
        return total_confidence / len(conditions)
    
    def _estimate_confidence_with_gaps(self, missing_facts: List[MissingFact], 
                                     current_confidence: float) -> float:
        """Estimate potential confidence if gaps were filled"""
        if not missing_facts:
            return current_confidence
        
        potential_improvement = sum(fact.confidence_impact for fact in missing_facts)
        estimated_confidence = min(current_confidence + potential_improvement, 1.0)
        
        return estimated_confidence
    
    def _generate_recommendations(self, missing_facts: List[MissingFact], 
                                gap_summary: Dict[str, Any]) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        critical_count = gap_summary.get('critical_count', 0)
        total_gaps = gap_summary.get('total_gaps', 0)
        
        if critical_count > 0:
            recommendations.append(f"PRIORITET 1: Afklar {critical_count} kritiske faktuelle mangler før fortsættelse")
        
        if total_gaps > 5:
            recommendations.append("Overvej systematisk informationsindsamling gennem struktureret interview")
        
        if gap_summary.get('average_impact', 0) > 0.5:
            recommendations.append("Høj påvirkning af manglende facts - anbefal grundig dokumentation")
        
        # Type-specific recommendations
        by_type = gap_summary.get('by_type', {})
        if by_type.get('temporal_information', 0) > 0:
            recommendations.append("Indhent præcise datoer og tidsperioder for alle relevante begivenheder")
        
        if by_type.get('supporting_evidence', 0) > 0:
            recommendations.append("Styrk eksisterende facts med yderligere dokumentation")
        
        return recommendations
    
    def prioritize_missing_facts(self, missing_facts: List[MissingFact], 
                               rule_importance: float = 1.0) -> List[PrioritizedFact]:
        """
        Prioriter manglende fakta efter juridisk vigtighed
        
        Args:
            missing_facts: List of missing facts to prioritize
            rule_importance: Importance weight of the rule (0.0-1.0)
            
        Returns:
            List of prioritized missing facts
        """
        prioritized = []
        
        for fact in missing_facts:
            # Calculate priority score
            severity_weight = {
                GapSeverity.CRITICAL: 1.0,
                GapSeverity.HIGH: 0.8,
                GapSeverity.MEDIUM: 0.6,
                GapSeverity.LOW: 0.4,
                GapSeverity.INFORMATIONAL: 0.2
            }
            
            priority_score = (
                severity_weight[fact.severity] * 0.4 +
                fact.legal_importance * 0.3 +
                fact.confidence_impact * 0.2 +
                rule_importance * 0.1
            )
            
            # Determine urgency level
            if fact.severity == GapSeverity.CRITICAL:
                urgency = "ØJEBLIKKELIG"
            elif fact.severity == GapSeverity.HIGH:
                urgency = "HØJ"
            elif fact.severity == GapSeverity.MEDIUM:
                urgency = "MEDIUM"
            else:
                urgency = "LAV"
            
            # Estimate collection difficulty
            if fact.gap_type in [FactGapType.MANDATORY_ELEMENT, FactGapType.SUPPORTING_EVIDENCE]:
                difficulty = "MEDIUM"
            elif fact.gap_type == FactGapType.PROCEDURAL_REQUIREMENT:
                difficulty = "HØJ"
            else:
                difficulty = "LAV"
            
            prioritized_fact = PrioritizedFact(
                missing_fact=fact,
                priority_score=priority_score,
                urgency_level=urgency,
                collection_difficulty=difficulty,
                expected_impact=fact.confidence_impact,
                suggested_timeline="1-3 dage" if urgency in ["ØJEBLIKKELIG", "HØJ"] else "1-2 uger"
            )
            prioritized.append(prioritized_fact)
        
        # Sort by priority score
        prioritized.sort(key=lambda p: p.priority_score, reverse=True)
        
        return prioritized
    
    def suggest_fact_gathering_questions(self, missing_facts: List[MissingFact]) -> List[str]:
        """
        Generate specific questions to gather missing facts
        
        Args:
            missing_facts: List of missing facts
            
        Returns:
            List of specific fact-gathering questions
        """
        questions = []
        
        # Group by type for better organization
        by_type = {}
        for fact in missing_facts:
            fact_type = fact.gap_type.value
            if fact_type not in by_type:
                by_type[fact_type] = []
            by_type[fact_type].append(fact)
        
        # Generate type-specific questions
        for gap_type, facts in by_type.items():
            if gap_type == 'mandatory_element':
                questions.append("GRUNDLÆGGENDE FAKTA:")
                for fact in facts:
                    questions.extend([f"  - {q}" for q in fact.suggested_questions])
            
            elif gap_type == 'temporal_information':
                questions.append("TIDSRELATEREDE OPLYSNINGER:")
                for fact in facts:
                    questions.extend([f"  - {q}" for q in fact.suggested_questions])
            
            elif gap_type == 'supporting_evidence':
                questions.append("UNDERSTØTTENDE DOKUMENTATION:")
                for fact in facts:
                    questions.extend([f"  - {q}" for q in fact.suggested_questions])
        
        return questions

# Utility functions
def create_missing_facts_detector() -> MissingFactsDetector:
    """Factory function to create missing facts detector"""
    return MissingFactsDetector()

def analyze_missing_facts(facts: List[Dict[str, Any]], 
                         legal_issues: List[Dict[str, Any]],
                         research_results: List[Dict[str, Any]], 
                         case_title: str = "Legal Case") -> FactGapAnalysis:
    """Convenience function for missing facts analysis"""
    detector = create_missing_facts_detector()
    return detector.identify_missing_facts(facts, legal_issues)

def analyze_fact_gaps(facts: List[Dict[str, Any]], 
                     legal_issues: List[Dict[str, Any]],
                     research_results: List[Dict[str, Any]], 
                     case_title: str = "Legal Case") -> FactGapAnalysis:
    """
    Analyze fact gaps for integration with subsumption engine
    
    Args:
        facts: List of extracted facts
        legal_issues: List of legal issues/rules
        research_results: List of research results
        case_title: Case title for analysis
        
    Returns:
        FactGapAnalysis with identified gaps
    """
    detector = create_missing_facts_detector()
    
    # Convert facts to LegalFact format
    from .subsumption_matcher import LegalFact
    legal_facts = [LegalFact.from_existing_fact(fact) for fact in facts]
    
    # Create basic rule conditions from legal issues
    from .subsumption_matcher import RuleCondition, ConditionType
    rule_conditions = []
    
    for issue in legal_issues:
        condition = RuleCondition(
            condition_id=issue.get('issue_id', 'unknown'),
            condition_text=issue.get('description', ''),
            condition_type=ConditionType.MANDATORY,
            legal_concepts=[],
            required_facts=[issue.get('description', '').lower()],
            confidence_threshold=0.6
        )
        rule_conditions.append(condition)
    
    # Perform gap analysis
    return detector.identify_missing_facts(legal_facts, rule_conditions) 