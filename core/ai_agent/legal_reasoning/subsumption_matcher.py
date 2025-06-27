# Enhanced Subsumption Matcher - Phase 5A Implementation
"""
Advanced fact-to-rule matching with explicit evidence tracking.
Implements sporbar subsumtion for professional legal analysis.

Part of Phase 5A: Critical Subsumption implementation.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum
import re
import logging
from datetime import datetime

# Import existing classes
from .legal_types import LegalRule, RuleMatchStrength, SubsumptionType

class ConditionType(Enum):
    """Types of rule conditions"""
    MANDATORY = "mandatory"      # Must be fulfilled
    OPTIONAL = "optional"        # Can enhance the case
    ALTERNATIVE = "alternative"  # One of several options
    EXCEPTION = "exception"      # Exception to rule

@dataclass
class SourceLocation:
    """Detailed source location tracking for evidence chains"""
    document_name: str
    page_number: Optional[int] = None
    paragraph_number: Optional[int] = None
    line_number: Optional[int] = None
    text_position: Optional[Tuple[int, int]] = None  # start, end positions
    
    def __str__(self) -> str:
        location_parts = [self.document_name]
        if self.page_number:
            location_parts.append(f"side {self.page_number}")
        if self.paragraph_number:
            location_parts.append(f"afsnit {self.paragraph_number}")
        return ", ".join(location_parts)

@dataclass
class LegalFact:
    """Enhanced fact model with source traceability"""
    content: str
    source_document: str
    source_location: SourceLocation
    confidence: float
    fact_type: str
    legal_relevance: float
    supporting_evidence: List[str]
    contradicting_evidence: List[str] 
    extraction_metadata: Dict[str, Any]
    
    @classmethod
    def from_existing_fact(cls, fact_dict: Dict[str, Any]) -> 'LegalFact':
        """Convert existing fact format to enhanced LegalFact"""
        # Extract location from metadata if available
        metadata = fact_dict.get('metadata', {})
        position = metadata.get('position', 0)
        
        source_location = SourceLocation(
            document_name=fact_dict.get('source_document', 'Unknown'),
            text_position=(position, position + len(fact_dict.get('text', '')))
        )
        
        return cls(
            content=fact_dict.get('text', ''),
            source_document=fact_dict.get('source_document', 'Unknown'),
            source_location=source_location,
            confidence=fact_dict.get('confidence', 0.5),
            fact_type=fact_dict.get('fact_type', 'general'),
            legal_relevance=0.7,  # Default relevance
            supporting_evidence=[],
            contradicting_evidence=[],
            extraction_metadata=metadata
        )

@dataclass
class RuleCondition:
    """Individual rule condition for precise matching"""
    condition_id: str
    condition_text: str
    condition_type: ConditionType
    legal_concepts: List[str]
    required_facts: List[str]
    confidence_threshold: float = 0.6
    
@dataclass
class ConditionMatch:
    """Match between facts and a specific rule condition"""
    condition: RuleCondition
    matching_facts: List[LegalFact]
    match_confidence: float
    gaps: List[str]
    explicit_reasoning: str
    supporting_evidence: List[str]

@dataclass
class EvidenceChain:
    """Traceable evidence from source to conclusion"""
    source_document: str
    source_location: SourceLocation
    extracted_fact: LegalFact
    matching_rule_condition: str
    legal_rule: LegalRule
    match_confidence: float
    reasoning_steps: List[str]
    supporting_citations: List[str]

@dataclass
class SubsumptionAnalysis:
    """Complete analysis of how a rule applies to facts"""
    rule: LegalRule
    condition_matches: List[ConditionMatch]
    overall_confidence: float
    missing_conditions: List[str]
    explicit_conclusion: str
    evidence_chains: List[EvidenceChain]

class EnhancedSubsumptionMatcher:
    """
    Advanced fact-to-rule matching with explicit evidence tracking.
    
    Implements the core Phase 5A requirement:
    "Eksplicit fremvisning: Regel A gælder, fordi betingelse X er opfyldt ifølge fakta Y"
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.legal_concepts = self._load_legal_concepts()
        self.condition_patterns = self._load_condition_patterns()
    
    def _load_legal_concepts(self) -> Dict[str, List[str]]:
        """Load legal concept mappings for enhanced matching"""
        return {
            'skattepligt': [
                'fuldt skattepligtig', 'begrænset skattepligtig',
                'skattesubjekt', 'skatteyderen', 'indkomstskattepligtig',
                'skattepligt', 'skatteansvar'
            ],
            'bopæl': [
                'hjemsted', 'bolig', 'ophold', 'tilknytning',
                'fast bopæl', 'midlertidig bopæl', 'bopæl',
                'skattemæssigt hjemsted', 'opholdsted'
            ],
            'person': [
                'person', 'fysisk person', 'individ', 'borger',
                'skatteyder', 'subjekt'
            ],
            'flytning': [
                'flytter', 'flytning', 'fraflytning', 'tilflytning',
                'ophør', 'ophører', 'forlade', 'udvandring'
            ],
            'udland': [
                'udland', 'udenlandsk', 'international', 'fremmed land',
                'anden stat', 'udlandet'
            ]
        }
    
    def _load_condition_patterns(self) -> Dict[str, List[str]]:
        """Load patterns for detecting rule conditions"""
        return {
            'person_condition': [
                r'personer?', r'fysiske personer?', r'individer?'
            ],
            'residence_condition': [
                r'bopæl', r'hjemsted', r'opholdsted', r'bolig'
            ],
            'location_condition': [
                r'i Danmark', r'her i landet', r'på dansk område'
            ],
            'temporal_condition': [
                r'når', r'hvis', r'såfremt', r'under forudsætning'
            ]
        }
    
    def explicit_fact_rule_matching(self, facts: List[Dict], rule: LegalRule) -> SubsumptionAnalysis:
        """
        Core method: Eksplicit fact-to-rule matching with evidence tracking
        
        Args:
            facts: List of extracted facts from document
            rule: Legal rule to match against
            
        Returns:
            SubsumptionAnalysis with explicit reasoning for each condition
        """
        self.logger.info(f"Starting explicit fact-rule matching for rule: {rule.law_source} {rule.paragraph}")
        
        # Convert facts to enhanced format
        enhanced_facts = [LegalFact.from_existing_fact(fact) for fact in facts]
        
        # Parse rule into structured conditions
        structured_conditions = self._parse_rule_conditions(rule)
        
        # Match each condition against facts
        condition_matches = []
        evidence_chains = []
        
        for condition in structured_conditions:
            self.logger.debug(f"Matching condition: {condition.condition_text}")
            
            # Find facts matching this condition
            matching_facts = self._find_matching_facts(enhanced_facts, condition)
            
            # Calculate match confidence
            match_confidence = self._calculate_match_confidence(matching_facts, condition)
            
            # Identify gaps in the match
            gaps = self._identify_condition_gaps(matching_facts, condition)
            
            # Generate explicit reasoning
            explicit_reasoning = self._generate_condition_reasoning(matching_facts, condition, gaps)
            
            # Build evidence chain for this condition
            if matching_facts:
                evidence_chain = self._build_evidence_chain(matching_facts[0], condition, rule)
                evidence_chains.append(evidence_chain)
            
            condition_match = ConditionMatch(
                condition=condition,
                matching_facts=matching_facts,
                match_confidence=match_confidence,
                gaps=gaps,
                explicit_reasoning=explicit_reasoning,
                supporting_evidence=[fact.content for fact in matching_facts]
            )
            condition_matches.append(condition_match)
        
        # Calculate overall confidence
        overall_confidence = self._calculate_overall_confidence(condition_matches)
        
        # Identify missing conditions
        missing_conditions = self._identify_missing_conditions(condition_matches)
        
        # Generate explicit conclusion
        explicit_conclusion = self._generate_explicit_conclusion(rule, condition_matches)
        
        analysis = SubsumptionAnalysis(
            rule=rule,
            condition_matches=condition_matches,
            overall_confidence=overall_confidence,
            missing_conditions=missing_conditions,
            explicit_conclusion=explicit_conclusion,
            evidence_chains=evidence_chains
        )
        
        self.logger.info(f"Completed explicit matching with confidence: {overall_confidence:.2f}")
        return analysis
    
    def _parse_rule_conditions(self, rule: LegalRule) -> List[RuleCondition]:
        """Parse legal rule into structured conditions"""
        conditions = []
        
        # For KSL § 1 stk 1 nr 1 - example implementation
        if 'kildeskatteloven' in rule.law_source.lower() and '§ 1' in rule.paragraph:
            conditions = [
                RuleCondition(
                    condition_id="ksl_1_person",
                    condition_text="Personer",
                    condition_type=ConditionType.MANDATORY,
                    legal_concepts=self.legal_concepts.get('person', []),
                    required_facts=['person', 'individ', 'fysisk person'],
                    confidence_threshold=0.7
                ),
                RuleCondition(
                    condition_id="ksl_1_bopael",
                    condition_text="der har bopæl her i landet",
                    condition_type=ConditionType.MANDATORY,
                    legal_concepts=self.legal_concepts.get('bopæl', []),
                    required_facts=['bopæl', 'hjemsted', 'bolig i Danmark'],
                    confidence_threshold=0.7
                )
            ]
        else:
            # Generic rule parsing
            conditions = self._generic_rule_parsing(rule)
        
        return conditions
    
    def _generic_rule_parsing(self, rule: LegalRule) -> List[RuleCondition]:
        """Generic parsing for rules not specifically implemented"""
        conditions = []
        elements = rule.elements if rule.elements else [rule.rule_text]
        
        for i, element in enumerate(elements):
            condition = RuleCondition(
                condition_id=f"condition_{i}",
                condition_text=element,
                condition_type=ConditionType.MANDATORY,
                legal_concepts=[],
                required_facts=[element.lower()],
                confidence_threshold=0.6
            )
            conditions.append(condition)
        
        return conditions
    
    def _find_matching_facts(self, facts: List[LegalFact], condition: RuleCondition) -> List[LegalFact]:
        """Find facts that match a specific rule condition"""
        matching_facts = []
        
        for fact in facts:
            match_score = self._calculate_fact_condition_match(fact, condition)
            if match_score > condition.confidence_threshold:
                matching_facts.append(fact)
        
        # Sort by relevance
        matching_facts.sort(key=lambda f: self._calculate_fact_condition_match(f, condition), reverse=True)
        
        return matching_facts
    
    def _calculate_fact_condition_match(self, fact: LegalFact, condition: RuleCondition) -> float:
        """Calculate how well a fact matches a rule condition"""
        score = 0.0
        fact_text_lower = fact.content.lower()
        condition_text_lower = condition.condition_text.lower()
        
        # Direct text match
        if any(req_fact in fact_text_lower for req_fact in condition.required_facts):
            score += 0.4
        
        # Legal concept match
        for concept_group in condition.legal_concepts:
            if concept_group.lower() in fact_text_lower:
                score += 0.3
        
        # Semantic similarity (simplified)
        if self._simple_semantic_match(fact_text_lower, condition_text_lower):
            score += 0.2
        
        # Boost for high-confidence facts
        score *= fact.confidence
        
        return min(score, 1.0)
    
    def _simple_semantic_match(self, text1: str, text2: str) -> bool:
        """Simple semantic matching using word overlap"""
        words1 = set(text1.split())
        words2 = set(text2.split())
        overlap = len(words1.intersection(words2))
        return overlap > 0
    
    def _calculate_match_confidence(self, matching_facts: List[LegalFact], condition: RuleCondition) -> float:
        """Calculate confidence for condition match"""
        if not matching_facts:
            return 0.0
        
        # Average confidence of matching facts
        avg_fact_confidence = sum(fact.confidence for fact in matching_facts) / len(matching_facts)
        
        # Number of supporting facts (more facts = higher confidence)
        fact_count_boost = min(len(matching_facts) * 0.1, 0.3)
        
        return min(avg_fact_confidence + fact_count_boost, 1.0)
    
    def _identify_condition_gaps(self, matching_facts: List[LegalFact], condition: RuleCondition) -> List[str]:
        """Identify missing elements for complete condition fulfillment"""
        gaps = []
        
        if not matching_facts:
            gaps.append(f"Ingen fakta fundet for betingelse: {condition.condition_text}")
            return gaps
        
        # Check if all required facts are covered
        covered_facts = set()
        for fact in matching_facts:
            for req_fact in condition.required_facts:
                if req_fact.lower() in fact.content.lower():
                    covered_facts.add(req_fact)
        
        missing_facts = set(condition.required_facts) - covered_facts
        for missing in missing_facts:
            gaps.append(f"Mangler dokumentation for: {missing}")
        
        return gaps
    
    def _generate_condition_reasoning(self, matching_facts: List[LegalFact], 
                                   condition: RuleCondition, gaps: List[str]) -> str:
        """Generate explicit reasoning for condition match"""
        if not matching_facts:
            return f"Betingelse '{condition.condition_text}' er IKKE opfyldt - ingen matchende fakta fundet."
        
        fact_descriptions = []
        for fact in matching_facts[:2]:  # Top 2 facts
            fact_descriptions.append(f"'{fact.content}' (confidence: {fact.confidence:.2f})")
        
        reasoning = f"Betingelse '{condition.condition_text}' er opfyldt baseret på: {', '.join(fact_descriptions)}"
        
        if gaps:
            reasoning += f". Men bemærk: {'; '.join(gaps)}"
        
        return reasoning
    
    def _build_evidence_chain(self, fact: LegalFact, condition: RuleCondition, rule: LegalRule) -> EvidenceChain:
        """Build traceable evidence chain for fact-rule connection"""
        reasoning_steps = [
            f"1. Kilde: {fact.source_location}",
            f"2. Udtrukket fakta: '{fact.content}' (tillid: {fact.confidence:.2f})",
            f"3. Matchet med regel: {rule.law_source} {rule.paragraph}",
            f"4. Opfylder betingelse: '{condition.condition_text}'",
            f"5. Match styrke: {self._calculate_fact_condition_match(fact, condition):.2f}"
        ]
        
        return EvidenceChain(
            source_document=fact.source_document,
            source_location=fact.source_location,
            extracted_fact=fact,
            matching_rule_condition=condition.condition_text,
            legal_rule=rule,
            match_confidence=self._calculate_fact_condition_match(fact, condition),
            reasoning_steps=reasoning_steps,
            supporting_citations=[f"{rule.law_source} {rule.paragraph}"]
        )
    
    def _calculate_overall_confidence(self, condition_matches: List[ConditionMatch]) -> float:
        """Calculate overall confidence for the rule application"""
        if not condition_matches:
            return 0.0
        
        mandatory_matches = [m for m in condition_matches if m.condition.condition_type == ConditionType.MANDATORY]
        
        if not mandatory_matches:
            return 0.0
        
        # All mandatory conditions must have reasonable confidence
        mandatory_confidences = [m.match_confidence for m in mandatory_matches]
        min_mandatory = min(mandatory_confidences)
        avg_mandatory = sum(mandatory_confidences) / len(mandatory_confidences)
        
        # Conservative approach: limited by weakest mandatory condition
        return min(min_mandatory * 1.2, avg_mandatory, 1.0)
    
    def _identify_missing_conditions(self, condition_matches: List[ConditionMatch]) -> List[str]:
        """Identify conditions that are not sufficiently fulfilled"""
        missing = []
        
        for match in condition_matches:
            if match.condition.condition_type == ConditionType.MANDATORY and match.match_confidence < 0.6:
                missing.append(f"Utilstrækkelig dokumentation for: {match.condition.condition_text}")
        
        return missing
    
    def _generate_explicit_conclusion(self, rule: LegalRule, condition_matches: List[ConditionMatch]) -> str:
        """Generate explicit conclusion with reasoning"""
        rule_ref = f"{rule.law_source} {rule.paragraph}"
        
        # Check if all mandatory conditions are met
        mandatory_matches = [m for m in condition_matches if m.condition.condition_type == ConditionType.MANDATORY]
        
        if not mandatory_matches:
            return f"{rule_ref} kan ikke anvendes - ingen betingelser identificeret."
        
        fulfilled = [m for m in mandatory_matches if m.match_confidence >= 0.6]
        
        if len(fulfilled) == len(mandatory_matches):
            conclusion = f"{rule_ref} GÆLDER, fordi alle betingelser er opfyldt:"
            for match in fulfilled:
                conclusion += f"\n- {match.explicit_reasoning}"
        else:
            unfulfilled = [m for m in mandatory_matches if m.match_confidence < 0.6]
            conclusion = f"{rule_ref} gælder IKKE fuldt ud. Problem med:"
            for match in unfulfilled:
                conclusion += f"\n- {match.explicit_reasoning}"
        
        return conclusion

    def trace_evidence_chain(self, fact: LegalFact, rule_condition: str) -> EvidenceChain:
        """
        Create traceable evidence chain: Document → Fact → Rule → Conclusion
        
        Args:
            fact: Legal fact to trace
            rule_condition: Rule condition being matched
            
        Returns:
            Complete evidence chain for traceability
        """
        # This is a simplified implementation for the interface
        # Full implementation would be integrated with the matching process
        reasoning_steps = [
            f"1. Dokument: {fact.source_location}",
            f"2. Fakta: '{fact.content}'",
            f"3. Regel betingelse: '{rule_condition}'"
        ]
        
        return EvidenceChain(
            source_document=fact.source_document,
            source_location=fact.source_location,
            extracted_fact=fact,
            matching_rule_condition=rule_condition,
            legal_rule=None,  # Would be provided in full implementation
            match_confidence=fact.confidence,
            reasoning_steps=reasoning_steps,
            supporting_citations=[]
        )

    def perform_subsumption_analysis(self, facts: List[Dict], rule_text: str, rule_source: str) -> SubsumptionAnalysis:
        """
        Perform subsumption analysis with a rule text and source
        
        Args:
            facts: List of extracted facts
            rule_text: Text of the legal rule
            rule_source: Source of the legal rule
            
        Returns:
            SubsumptionAnalysis with detailed matching results
        """
        # Create a LegalRule object from the text and source
        from .legal_types import LegalRule
        
        # Create a basic rule structure
        rule = LegalRule(
            rule_id=f"rule_{hash(rule_text) % 10000}",
            law_source=rule_source,
            paragraph="",
            rule_text=rule_text,
            elements=[rule_text],  # Simple implementation
            conditions=[],
            exceptions=[],
            consequences=[],
            confidence=0.9,  # Default confidence for legal rules
            source_metadata={"created_from": "text_analysis", "rule_source": rule_source}
        )
        
        # Perform the explicit fact-rule matching
        return self.explicit_fact_rule_matching(facts, rule)
    
    def analyze_subsumption(self, facts: List[Dict], rule: Dict) -> SubsumptionAnalysis:
        """
        Main analyze_subsumption method that AgentController expects
        
        Args:
            facts: List of extracted facts from document
            rule: Legal rule dictionary with 'text' and 'reference' keys
            
        Returns:
            SubsumptionAnalysis with explicit reasoning
        """
        # Extract rule information
        rule_text = rule.get('text', '')
        rule_source = rule.get('source', rule.get('reference', 'Unknown'))
        
        # Perform subsumption analysis
        return self.perform_subsumption_analysis(facts, rule_text, rule_source) 