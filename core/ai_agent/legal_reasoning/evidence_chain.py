# Evidence Chain Builder for JAILA AI-Agent
"""
Evidence Chain Builder for JAILA AI-Agent
Provides traceable evidence trails: Facts → Rules → Conclusions
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple
from enum import Enum
import logging
from datetime import datetime
import uuid

logger = logging.getLogger(__name__)

class EvidenceType(Enum):
    """Types of evidence in legal analysis"""
    PRIMARY_FACT = "PRIMARY_FACT"           # Direct factual evidence
    SUPPORTING_FACT = "SUPPORTING_FACT"     # Supporting factual evidence
    LEGAL_RULE = "LEGAL_RULE"               # Legal rules and provisions
    PRECEDENT = "PRECEDENT"                 # Case law and precedents
    INTERPRETATION = "INTERPRETATION"       # Legal interpretations
    EXPERT_OPINION = "EXPERT_OPINION"       # Expert legal opinions
    CIRCUMSTANTIAL = "CIRCUMSTANTIAL"       # Circumstantial evidence

class EvidenceStrength(Enum):
    """Strength of evidence"""
    CONCLUSIVE = "CONCLUSIVE"               # Definitive proof
    STRONG = "STRONG"                       # Strong evidence
    MODERATE = "MODERATE"                   # Moderate evidence
    WEAK = "WEAK"                          # Weak evidence
    INSUFFICIENT = "INSUFFICIENT"           # Insufficient evidence

class BurdenOfProof(Enum):
    """Burden of proof standards"""
    BEYOND_REASONABLE_DOUBT = "BEYOND_REASONABLE_DOUBT"    # Criminal standard
    CLEAR_AND_CONVINCING = "CLEAR_AND_CONVINCING"          # High civil standard
    PREPONDERANCE = "PREPONDERANCE"                         # Standard civil standard
    ADMINISTRATIVE = "ADMINISTRATIVE"                        # Administrative standard
    PRIMA_FACIE = "PRIMA_FACIE"                            # Initial burden

@dataclass
class Evidence:
    """Represents a piece of evidence in the legal analysis"""
    evidence_id: str
    content: str
    evidence_type: EvidenceType
    strength: EvidenceStrength
    source_document: str
    source_location: str  # page, paragraph, section
    confidence: float
    timestamp: datetime = field(default_factory=datetime.now)
    
    # Metadata
    extracted_by: str = "JAILA_AI_Agent"
    verified: bool = False
    contradicted_by: List[str] = field(default_factory=list)
    supports: List[str] = field(default_factory=list)

@dataclass
class EvidenceLink:
    """Represents a link between pieces of evidence"""
    link_id: str
    from_evidence_id: str
    to_evidence_id: str
    relationship_type: str  # "supports", "contradicts", "clarifies", "exemplifies"
    strength: float
    reasoning: str

@dataclass
class ReasoningStep:
    """Represents a step in the reasoning chain"""
    step_id: str
    step_type: str  # "fact_extraction", "rule_application", "subsumption", "conclusion"
    input_evidence: List[str]  # Evidence IDs
    output_evidence: List[str]  # Evidence IDs
    reasoning: str
    confidence: float
    timestamp: datetime = field(default_factory=datetime.now)

@dataclass
class EvidenceChain:
    """Complete evidence chain from facts to conclusion"""
    chain_id: str
    case_title: str
    legal_question: str
    evidence_items: List[Evidence]
    evidence_links: List[EvidenceLink]
    reasoning_steps: List[ReasoningStep]
    conclusion: str
    overall_confidence: float
    burden_of_proof: BurdenOfProof
    burden_met: bool
    gaps_identified: List[str]
    recommendations: List[str]
    created_at: datetime = field(default_factory=datetime.now)

class EvidenceChainBuilder:
    """Builds and manages evidence chains for legal analysis"""
    
    def __init__(self):
        self.current_chain: Optional[EvidenceChain] = None
        self.evidence_registry: Dict[str, Evidence] = {}
        
        # Danish legal burden of proof standards
        self.danish_burden_standards = {
            'skatteret': BurdenOfProof.ADMINISTRATIVE,
            'civilret': BurdenOfProof.PREPONDERANCE,
            'strafferet': BurdenOfProof.BEYOND_REASONABLE_DOUBT,
            'forvaltningsret': BurdenOfProof.ADMINISTRATIVE
        }
        
        # Evidence strength thresholds
        self.strength_thresholds = {
            EvidenceStrength.CONCLUSIVE: 0.95,
            EvidenceStrength.STRONG: 0.80,
            EvidenceStrength.MODERATE: 0.60,
            EvidenceStrength.WEAK: 0.40,
            EvidenceStrength.INSUFFICIENT: 0.0
        }
    
    def start_new_chain(self, case_title: str, legal_question: str, 
                       legal_domain: str = 'skatteret') -> str:
        """Start a new evidence chain"""
        chain_id = str(uuid.uuid4())
        
        # Determine appropriate burden of proof
        burden_of_proof = self.danish_burden_standards.get(
            legal_domain, BurdenOfProof.ADMINISTRATIVE
        )
        
        self.current_chain = EvidenceChain(
            chain_id=chain_id,
            case_title=case_title,
            legal_question=legal_question,
            evidence_items=[],
            evidence_links=[],
            reasoning_steps=[],
            conclusion="",
            overall_confidence=0.0,
            burden_of_proof=burden_of_proof,
            burden_met=False,
            gaps_identified=[],
            recommendations=[]
        )
        
        logger.info(f"Started new evidence chain: {chain_id} for case: {case_title}")
        return chain_id
    
    def add_evidence(self, content: str, evidence_type: EvidenceType, 
                    source_document: str, source_location: str, 
                    confidence: float) -> str:
        """Add a piece of evidence to the current chain"""
        # Auto-start chain if none exists (fixes Agent Controller integration)
        if not self.current_chain:
            self.start_new_chain(
                case_title="Evidence Collection",
                legal_question="Evidence Analysis",
                legal_domain='skatteret'
            )
        
        evidence_id = str(uuid.uuid4())
        strength = self._calculate_evidence_strength(confidence, evidence_type)
        
        evidence = Evidence(
            evidence_id=evidence_id,
            content=content,
            evidence_type=evidence_type,
            strength=strength,
            source_document=source_document,
            source_location=source_location,
            confidence=confidence
        )
        
        self.current_chain.evidence_items.append(evidence)
        self.evidence_registry[evidence_id] = evidence
        
        logger.debug(f"Added evidence {evidence_id}: {content[:100]}...")
        return evidence_id
    
    def add_evidence_from_facts(self, facts: List[Dict[str, Any]]) -> List[str]:
        """Add evidence from extracted facts"""
        evidence_ids = []
        
        for fact in facts:
            content = str(fact.get('content', ''))
            source = str(fact.get('source', 'unknown'))
            confidence = float(fact.get('confidence', 0.5))
            
            # Determine evidence type based on fact content
            evidence_type = self._classify_fact_as_evidence(content)
            
            evidence_id = self.add_evidence(
                content=content,
                evidence_type=evidence_type,
                source_document=source,
                source_location=fact.get('location', 'unknown'),
                confidence=confidence
            )
            evidence_ids.append(evidence_id)
        
        return evidence_ids
    
    def add_evidence_from_research(self, research_results: List[Dict[str, Any]]) -> List[str]:
        """Add evidence from RAG research results"""
        evidence_ids = []
        
        for result in research_results:
            content = str(result.get('content', ''))
            source = str(result.get('source', 'legal_database'))
            confidence = float(result.get('relevance_score', 0.7))
            
            # Legal research typically provides rules and precedents
            evidence_type = EvidenceType.LEGAL_RULE
            if 'dom' in content.lower() or 'afgørelse' in content.lower():
                evidence_type = EvidenceType.PRECEDENT
            
            evidence_id = self.add_evidence(
                content=content,
                evidence_type=evidence_type,
                source_document=source,
                source_location=result.get('citation', 'unknown'),
                confidence=confidence
            )
            evidence_ids.append(evidence_id)
        
        return evidence_ids
    
    def link_evidence(self, from_evidence_id: str, to_evidence_id: str, 
                     relationship_type: str, strength: float, reasoning: str) -> str:
        """Create a link between two pieces of evidence"""
        if not self.current_chain:
            raise ValueError("No active evidence chain.")
        
        link_id = str(uuid.uuid4())
        
        link = EvidenceLink(
            link_id=link_id,
            from_evidence_id=from_evidence_id,
            to_evidence_id=to_evidence_id,
            relationship_type=relationship_type,
            strength=strength,
            reasoning=reasoning
        )
        
        self.current_chain.evidence_links.append(link)
        
        # Update evidence supports/contradicts lists
        if relationship_type == "supports":
            from_evidence = self.evidence_registry.get(from_evidence_id)
            if from_evidence:
                from_evidence.supports.append(to_evidence_id)
        elif relationship_type == "contradicts":
            from_evidence = self.evidence_registry.get(from_evidence_id)
            if from_evidence:
                from_evidence.contradicted_by.append(to_evidence_id)
        
        logger.debug(f"Linked evidence {from_evidence_id} -> {to_evidence_id} ({relationship_type})")
        return link_id
    
    def add_reasoning_step(self, step_type: str, input_evidence_ids: List[str], 
                          output_evidence_ids: List[str], reasoning: str, 
                          confidence: float) -> str:
        """Add a reasoning step to the chain"""
        if not self.current_chain:
            raise ValueError("No active evidence chain.")
        
        step_id = str(uuid.uuid4())
        
        step = ReasoningStep(
            step_id=step_id,
            step_type=step_type,
            input_evidence=input_evidence_ids,
            output_evidence=output_evidence_ids,
            reasoning=reasoning,
            confidence=confidence
        )
        
        self.current_chain.reasoning_steps.append(step)
        logger.debug(f"Added reasoning step: {step_type}")
        return step_id
    
    def build_evidence_chain(self, condition_matches: List[Any], 
                           case_facts: List[Dict], 
                           research_results: List[Dict]) -> 'EvidenceChain':
        """
        Build evidence chain from condition matches, facts, and research
        This is the method that AgentController expects
        
        Args:
            condition_matches: List of condition matches from subsumption analysis
            case_facts: List of facts from case
            research_results: List of research results
            
        Returns:
            EvidenceChain object with all evidence linked
        """
        # Auto-start chain if none exists (fixes Agent Controller integration)
        if not self.current_chain:
            self.start_new_chain(
                case_title="Legal Analysis Case",
                legal_question="Subsumption Analysis",
                legal_domain='skatteret'
            )
        
        # Add facts as evidence
        fact_evidence_ids = []
        for fact in case_facts:
            try:
                evidence_id = self.add_evidence(
                    content=str(fact.get('text', fact.get('content', ''))),
                    evidence_type=EvidenceType.PRIMARY_FACT,
                    source_document=str(fact.get('source_document', 'case_document')),
                    source_location=str(fact.get('location', 'unknown')),
                    confidence=float(fact.get('confidence', 0.7))
                )
                fact_evidence_ids.append(evidence_id)
            except Exception as e:
                logger.warning(f"Failed to add fact as evidence: {e}")
        
        # Add research results as evidence
        research_evidence_ids = []
        for result in research_results:
            try:
                content = str(result.get('content', result.get('text', '')))
                if content.strip():
                    evidence_id = self.add_evidence(
                        content=content,
                        evidence_type=EvidenceType.LEGAL_RULE,
                        source_document=str(result.get('source', 'research')),
                        source_location=str(result.get('citation', 'unknown')),
                        confidence=float(result.get('confidence', 0.8))
                    )
                    research_evidence_ids.append(evidence_id)
            except Exception as e:
                logger.warning(f"Failed to add research result as evidence: {e}")
        
        # Process condition matches
        for match in condition_matches:
            try:
                # Add reasoning step for each condition match
                reasoning_text = getattr(match, 'explicit_reasoning', 'Condition match analysis')
                confidence = getattr(match, 'match_confidence', 0.5)
                
                # Create reasoning step
                step_id = self.add_reasoning_step(
                    step_type="condition_matching",
                    input_evidence_ids=fact_evidence_ids[:3],  # Limit to first 3 facts
                    output_evidence_ids=[],
                    reasoning=reasoning_text,
                    confidence=confidence
                )
                
                # Link related evidence
                for i, fact_id in enumerate(fact_evidence_ids[:2]):  # Link first 2 facts
                    for j, research_id in enumerate(research_evidence_ids[:2]):  # to first 2 research items
                        self.link_evidence(
                            from_evidence_id=fact_id,
                            to_evidence_id=research_id,
                            relationship_type="supports",
                            strength=confidence,
                            reasoning=f"Fact supports legal rule application"
                        )
                        
            except Exception as e:
                logger.warning(f"Failed to process condition match: {e}")
        
        # Return current chain (don't finalize here, let caller decide)
        return self.current_chain
    
    def build_subsumption_chain(self, subsumption_result: Any) -> str:
        """Build evidence chain from subsumption analysis"""
        # Auto-start chain if none exists (fixes Agent Controller integration)
        if not self.current_chain:
            self.start_new_chain(
                case_title="Subsumption Analysis",
                legal_question="Rule Application Analysis",
                legal_domain='skatteret'
            )
        
        # Add subsumption as reasoning step
        input_evidence = []
        output_evidence = []
        
        # Process condition matches if available
        condition_matches = getattr(subsumption_result, 'condition_matches', [])
        for match in condition_matches:
            # Process each matching fact
            matching_facts = getattr(match, 'matching_facts', [])
            for fact in matching_facts:
                # Add fact as evidence if not already present
                try:
                    fact_evidence_id = self.add_evidence(
                        content=getattr(fact, 'content', str(fact)),
                        evidence_type=EvidenceType.PRIMARY_FACT,
                        source_document=getattr(fact, 'source_document', 'case'),
                        source_location=str(getattr(fact, 'source_location', 'unknown')),
                        confidence=getattr(fact, 'confidence', 0.7)
                    )
                    input_evidence.append(fact_evidence_id)
                except Exception as e:
                    logger.warning(f"Failed to add fact evidence: {e}")
            
            # Add rule condition as evidence
            try:
                condition = getattr(match, 'condition', None)
                if condition:
                    rule_evidence_id = self.add_evidence(
                        content=getattr(condition, 'condition_text', 'Rule condition'),
                        evidence_type=EvidenceType.LEGAL_RULE,
                        source_document=getattr(subsumption_result, 'rule', {}).get('law_source', 'legal_rule'),
                        source_location="rule_condition",
                        confidence=0.9  # Rules are generally reliable
                    )
                    input_evidence.append(rule_evidence_id)
            except Exception as e:
                logger.warning(f"Failed to add rule evidence: {e}")
        
        # Add subsumption conclusion as evidence
        try:
            applicability = getattr(subsumption_result, 'applicability', 'APPLICABLE')
            confidence = getattr(subsumption_result, 'overall_confidence', 0.5)
            conclusion_evidence_id = self.add_evidence(
                content=f"Regel anvendelig med styrke {applicability}",
                evidence_type=EvidenceType.INTERPRETATION,
                source_document="subsumption_analysis",
                source_location="conclusion",
                confidence=confidence
            )
            output_evidence.append(conclusion_evidence_id)
        except Exception as e:
            logger.warning(f"Failed to add conclusion evidence: {e}")
        
        # Add reasoning step
        try:
            reasoning_chain = getattr(subsumption_result, 'reasoning_chain', 'Subsumption analysis performed')
            confidence = getattr(subsumption_result, 'overall_confidence', 0.5)
            step_id = self.add_reasoning_step(
                step_type="subsumption",
                input_evidence_ids=input_evidence,
                output_evidence_ids=output_evidence,
                reasoning=reasoning_chain,
                confidence=confidence
            )
            return step_id
        except Exception as e:
            logger.warning(f"Failed to add reasoning step: {e}")
            return ""
    
    def assess_burden_of_proof(self) -> Tuple[bool, str, List[str]]:
        """Assess whether burden of proof has been met"""
        # Auto-start chain if none exists (fixes Agent Controller integration)
        if not self.current_chain:
            self.start_new_chain(
                case_title="Burden of Proof Assessment",
                legal_question="Evidence Sufficiency Analysis",
                legal_domain='skatteret'
            )
        
        # Calculate overall evidence strength
        total_strength = 0.0
        evidence_count = 0
        gaps = []
        
        for evidence in self.current_chain.evidence_items:
            if evidence.evidence_type in [EvidenceType.PRIMARY_FACT, EvidenceType.SUPPORTING_FACT]:
                total_strength += evidence.confidence
                evidence_count += 1
        
        if evidence_count == 0:
            return False, "Ingen faktuel evidens identificeret", ["Mangler grundlæggende faktuelle oplysninger"]
        
        average_strength = total_strength / evidence_count
        
        # Determine threshold based on burden of proof
        burden_thresholds = {
            BurdenOfProof.BEYOND_REASONABLE_DOUBT: 0.95,
            BurdenOfProof.CLEAR_AND_CONVINCING: 0.85,
            BurdenOfProof.PREPONDERANCE: 0.60,
            BurdenOfProof.ADMINISTRATIVE: 0.70,
            BurdenOfProof.PRIMA_FACIE: 0.50
        }
        
        required_threshold = burden_thresholds[self.current_chain.burden_of_proof]
        burden_met = average_strength >= required_threshold
        
        # Identify gaps
        if not burden_met:
            gaps.append(f"Evidensstyrke ({average_strength:.2f}) under krævet tærskel ({required_threshold:.2f})")
        
        # Check for missing evidence types
        present_types = {evidence.evidence_type for evidence in self.current_chain.evidence_items}
        if EvidenceType.LEGAL_RULE not in present_types:
            gaps.append("Mangler juridisk grundlag")
        if EvidenceType.PRIMARY_FACT not in present_types:
            gaps.append("Mangler primære fakta")
        
        assessment = f"Bevisbyrde {'opfyldt' if burden_met else 'ikke opfyldt'} " \
                    f"(standard: {self.current_chain.burden_of_proof.value})"
        
        return burden_met, assessment, gaps
    
    def finalize_chain(self, conclusion: str) -> EvidenceChain:
        """Finalize the evidence chain with conclusion"""
        # Auto-start chain if none exists (fixes Agent Controller integration)
        if not self.current_chain:
            self.start_new_chain(
                case_title="Evidence Chain Finalization",
                legal_question="Final Analysis",
                legal_domain='skatteret'
            )
        
        # Set conclusion
        self.current_chain.conclusion = conclusion
        
        # Assess burden of proof
        burden_met, assessment, gaps = self.assess_burden_of_proof()
        self.current_chain.burden_met = burden_met
        self.current_chain.gaps_identified = gaps
        
        # Calculate overall confidence
        self._calculate_overall_confidence()
        
        # Generate recommendations
        self._generate_recommendations()
        
        logger.info(f"Finalized evidence chain {self.current_chain.chain_id}")
        
        # Return completed chain
        completed_chain = self.current_chain
        self.current_chain = None
        return completed_chain
    
    def _classify_fact_as_evidence(self, content: str) -> EvidenceType:
        """Classify a fact as an evidence type"""
        content_lower = content.lower()
        
        # Primary indicators
        if any(word in content_lower for word in ['person', 'navn', 'cpr', 'identitet']):
            return EvidenceType.PRIMARY_FACT
        
        # Supporting indicators
        if any(word in content_lower for word in ['dato', 'beløb', 'adresse', 'periode']):
            return EvidenceType.SUPPORTING_FACT
        
        # Default to primary fact
        return EvidenceType.PRIMARY_FACT
    
    def _calculate_evidence_strength(self, confidence: float, evidence_type: EvidenceType) -> EvidenceStrength:
        """Calculate evidence strength based on confidence and type"""
        # Adjust confidence based on evidence type
        type_adjustments = {
            EvidenceType.PRIMARY_FACT: 1.0,
            EvidenceType.SUPPORTING_FACT: 0.9,
            EvidenceType.LEGAL_RULE: 1.1,
            EvidenceType.PRECEDENT: 1.0,
            EvidenceType.INTERPRETATION: 0.8,
            EvidenceType.EXPERT_OPINION: 0.9,
            EvidenceType.CIRCUMSTANTIAL: 0.7
        }
        
        adjusted_confidence = confidence * type_adjustments.get(evidence_type, 1.0)
        adjusted_confidence = min(adjusted_confidence, 1.0)
        
        # Convert to strength enum
        if adjusted_confidence >= self.strength_thresholds[EvidenceStrength.CONCLUSIVE]:
            return EvidenceStrength.CONCLUSIVE
        elif adjusted_confidence >= self.strength_thresholds[EvidenceStrength.STRONG]:
            return EvidenceStrength.STRONG
        elif adjusted_confidence >= self.strength_thresholds[EvidenceStrength.MODERATE]:
            return EvidenceStrength.MODERATE
        elif adjusted_confidence >= self.strength_thresholds[EvidenceStrength.WEAK]:
            return EvidenceStrength.WEAK
        else:
            return EvidenceStrength.INSUFFICIENT
    
    def _calculate_overall_confidence(self):
        """Calculate overall confidence for the chain"""
        if not self.current_chain or not self.current_chain.evidence_items:
            self.current_chain.overall_confidence = 0.0
            return
        
        # Weight evidence by type and strength
        total_weighted_confidence = 0.0
        total_weight = 0.0
        
        type_weights = {
            EvidenceType.PRIMARY_FACT: 1.0,
            EvidenceType.SUPPORTING_FACT: 0.8,
            EvidenceType.LEGAL_RULE: 1.2,
            EvidenceType.PRECEDENT: 1.1,
            EvidenceType.INTERPRETATION: 0.9,
            EvidenceType.EXPERT_OPINION: 1.0,
            EvidenceType.CIRCUMSTANTIAL: 0.6
        }
        
        for evidence in self.current_chain.evidence_items:
            weight = type_weights.get(evidence.evidence_type, 1.0)
            total_weighted_confidence += evidence.confidence * weight
            total_weight += weight
        
        if total_weight > 0:
            self.current_chain.overall_confidence = total_weighted_confidence / total_weight
        else:
            self.current_chain.overall_confidence = 0.0
    
    def _generate_recommendations(self):
        """Generate recommendations based on evidence analysis"""
        if not self.current_chain:
            return
        
        recommendations = []
        
        # Recommendations based on burden of proof
        if not self.current_chain.burden_met:
            recommendations.append("Styrk evidensgrundlaget for at opfylde bevisbyrden")
        
        # Recommendations for missing evidence types
        present_types = {evidence.evidence_type for evidence in self.current_chain.evidence_items}
        
        if EvidenceType.LEGAL_RULE not in present_types:
            recommendations.append("Identificer relevant juridisk grundlag")
        
        if EvidenceType.PRECEDENT not in present_types:
            recommendations.append("Søg efter relevante præcedenser og afgørelser")
        
        # Recommendations for weak evidence
        weak_evidence = [e for e in self.current_chain.evidence_items 
                        if e.strength == EvidenceStrength.WEAK]
        if weak_evidence:
            recommendations.append(f"Styrk dokumentation for {len(weak_evidence)} svage evidenselementer")
        
        # Recommendations for gaps
        for gap in self.current_chain.gaps_identified:
            recommendations.append(f"Adresser evidensgab: {gap}")
        
        self.current_chain.recommendations = recommendations
    
    def generate_evidence_report(self, chain: EvidenceChain) -> str:
        """Generate a comprehensive evidence report"""
        report = f"# EVIDENSANALYSE: {chain.case_title}\n\n"
        report += f"**Juridisk spørgsmål:** {chain.legal_question}\n"
        report += f"**Bevisbyrde:** {chain.burden_of_proof.value}\n"
        report += f"**Bevisbyrde opfyldt:** {'Ja' if chain.burden_met else 'Nej'}\n"
        report += f"**Samlet tillid:** {chain.overall_confidence:.2f}\n\n"
        
        # Evidence summary
        report += "## EVIDENSOVERSIGT\n\n"
        evidence_by_type = {}
        for evidence in chain.evidence_items:
            if evidence.evidence_type not in evidence_by_type:
                evidence_by_type[evidence.evidence_type] = []
            evidence_by_type[evidence.evidence_type].append(evidence)
        
        for evidence_type, evidence_list in evidence_by_type.items():
            report += f"### {evidence_type.value} ({len(evidence_list)} elementer)\n"
            for evidence in evidence_list:
                report += f"- **{evidence.strength.value}** ({evidence.confidence:.2f}): "
                report += f"{evidence.content[:100]}...\n"
                report += f"  *Kilde: {evidence.source_document}*\n\n"
        
        # Reasoning chain
        if chain.reasoning_steps:
            report += "## RÆSONNERINGSKÆDE\n\n"
            for i, step in enumerate(chain.reasoning_steps, 1):
                report += f"### Trin {i}: {step.step_type.upper()}\n"
                report += f"**Tillid:** {step.confidence:.2f}\n\n"
                report += f"{step.reasoning}\n\n"
        
        # Gaps and recommendations
        if chain.gaps_identified:
            report += "## IDENTIFICEREDE HULLER\n\n"
            for gap in chain.gaps_identified:
                report += f"- {gap}\n"
            report += "\n"
        
        if chain.recommendations:
            report += "## ANBEFALINGER\n\n"
            for rec in chain.recommendations:
                report += f"- {rec}\n"
            report += "\n"
        
        # Conclusion
        report += f"## KONKLUSION\n\n{chain.conclusion}\n"
        
        return report

# Utility functions
def create_evidence_chain_builder() -> EvidenceChainBuilder:
    """Factory function to create evidence chain builder"""
    return EvidenceChainBuilder()

def build_evidence_chain_from_analysis(case_title: str, legal_question: str,
                                     facts: List[Dict[str, Any]], 
                                     research_results: List[Dict[str, Any]],
                                     subsumption_result: Any,
                                     conclusion: str) -> EvidenceChain:
    """Convenience function to build complete evidence chain"""
    builder = create_evidence_chain_builder()
    
    # Start chain
    chain_id = builder.start_new_chain(case_title, legal_question)
    
    # Add evidence from facts and research
    fact_evidence_ids = builder.add_evidence_from_facts(facts)
    research_evidence_ids = builder.add_evidence_from_research(research_results)
    
    # Build subsumption chain
    if subsumption_result:
        builder.build_subsumption_chain(subsumption_result)
    
    # Finalize chain
    return builder.finalize_chain(conclusion) 