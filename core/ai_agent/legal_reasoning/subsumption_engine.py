# Standard library imports
import logging
import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
from datetime import datetime

# Import shared legal types
from .legal_types import (
    LegalRule, 
    FactRuleMatch, 
    SubsumptionResult, 
    EnhancedSubsumptionResult,
    SubsumptionType,
    RuleMatchStrength
)

# Import enhanced Phase 5A components
try:
    from .subsumption_matcher import (
        EnhancedSubsumptionMatcher, 
        SubsumptionAnalysis, 
        ConditionMatch
    )
    from .evidence_chain import EvidenceChainBuilder, EvidenceChain
    from .missing_facts_detector import MissingFactsDetector, FactGapAnalysis
    ENHANCED_COMPONENTS_AVAILABLE = True
except ImportError:
    # Define placeholder classes for when enhanced components are not available
    @dataclass
    class SubsumptionAnalysis:
        rule: Any = None
        overall_confidence: float = 0.0
        condition_matches: List[Any] = None
        reasoning_chain: str = ""
        gaps_identified: List[str] = None
        recommendations: List[str] = None
        
        def __post_init__(self):
            if self.condition_matches is None:
                self.condition_matches = []
            if self.gaps_identified is None:
                self.gaps_identified = []
            if self.recommendations is None:
                self.recommendations = []
    
    @dataclass
    class EvidenceChain:
        chain_id: str = ""
        overall_confidence: float = 0.0
        evidence_items: List[Any] = None
        reasoning_steps: List[Any] = None
        
        def __post_init__(self):
            if self.evidence_items is None:
                self.evidence_items = []
            if self.reasoning_steps is None:
                self.reasoning_steps = []
    
    @dataclass
    class FactGapAnalysis:
        missing_facts: List[Any] = None
        recommendations: List[str] = None
        overall_completeness: float = 0.0
        confidence_impact: float = 0.0
        
        def __post_init__(self):
            if self.missing_facts is None:
                self.missing_facts = []
            if self.recommendations is None:
                self.recommendations = []
    
    ENHANCED_COMPONENTS_AVAILABLE = False

class SubsumptionEngine:
    """
    Core subsumption analysis engine
    Performs fact-to-rule matching for legal reasoning
    
    Enhanced with Phase 5A components for explicit reasoning and evidence tracking
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.legal_concepts = self._load_legal_concepts()
        self.rule_patterns = self._load_rule_patterns()
        
        # Initialize enhanced components if available
        if ENHANCED_COMPONENTS_AVAILABLE:
            self.enhanced_matcher = EnhancedSubsumptionMatcher()
            self.evidence_builder = EvidenceChainBuilder()
            self.gap_detector = MissingFactsDetector()
            self.logger.info("Enhanced Phase 5A components loaded successfully")
        else:
            self.enhanced_matcher = None
            self.evidence_builder = None
            self.gap_detector = None
            self.logger.warning("Enhanced Phase 5A components not available, using basic mode")
        
    def _load_legal_concepts(self) -> Dict[str, List[str]]:
        """Load legal concept mappings with hybrid learning integration"""
        try:
            # Try to load from the new hybrid system
            from core.ai_agent.config.danish_legal_concepts_loader import get_concepts_loader
            concepts_loader = get_concepts_loader()
            
            # Convert LegalConcept objects to the format expected by subsumption engine
            legal_concepts = {}
            for concept_name, concept in concepts_loader.concepts.items():
                legal_concepts[concept_name] = concept.all_terms()
            
            self.logger.info(f"Loaded {len(legal_concepts)} legal concepts from hybrid system")
            
            # Store reference to concepts loader for learning integration
            self.concepts_loader = concepts_loader
            
            return legal_concepts
            
        except Exception as e:
            self.logger.warning(f"Failed to load from hybrid system: {e}, using fallback")
            
            # Fallback to hardcoded concepts
            return {
                'skattepligt': [
                    'fuldt skattepligtig', 'begrænset skattepligtig', 
                    'skattesubjekt', 'skatteyderen', 'indkomstskattepligtig'
                ],
                'bopæl': [
                    'hjemsted', 'bolig', 'ophold', 'tilknytning', 
                    'fast bopæl', 'midlertidig bopæl'
                ],
                'indkomst': [
                    'løn', 'honorar', 'provision', 'bonus', 'naturalydelser',
                    'kapitalindkomst', 'aktieindkomst', 'renteindkomst'
                ],
                'fradrag': [
                    'ligningsmæssigt fradrag', 'standardfradrag', 'bundfradrag',
                    'befordringsfradrag', 'rejsefradrag'
                ],
                'koordination': [
                    'dobbeltbeskatning', 'udlandslempelse', 'creditlempelse',
                    'exemptionlempelse', 'skatteaftale'
                ]
            }
    
    def _load_rule_patterns(self) -> Dict[str, List[str]]:
        """Load rule pattern recognition"""
        return {
            'conditional_patterns': [
                r'hvis\s+(.+?)\s+så\s+(.+)',
                r'når\s+(.+?)\s+skal\s+(.+)',
                r'såfremt\s+(.+?)\s+(.+)',
                r'under\s+forudsætning\s+af\s+(.+?)\s+(.+)'
            ],
            'exception_patterns': [
                r'medmindre\s+(.+)',
                r'bortset\s+fra\s+(.+)',
                r'undtaget\s+(.+)',
                r'dog\s+ikke\s+(.+)'
            ],
            'requirement_patterns': [
                r'skal\s+(.+)',
                r'må\s+(.+)',
                r'kan\s+(.+)',
                r'er\s+forpligtet\s+til\s+(.+)'
            ]
        }
    
    def perform_subsumption(self, 
                          facts: List[Dict], 
                          legal_rules: List[LegalRule]) -> List[SubsumptionResult]:
        """
        Perform comprehensive subsumption analysis
        
        Args:
            facts: Extracted facts from case
            legal_rules: Applicable legal rules
            
        Returns:
            List of subsumption results ranked by relevance
        """
        results = []
        
        for rule in legal_rules:
            # Analyze each rule against the facts
            subsumption_result = self._analyze_rule_application(facts, rule)
            if subsumption_result.overall_match_strength != RuleMatchStrength.NO_MATCH:
                results.append(subsumption_result)
        
        # Sort by confidence and match strength
        results.sort(key=lambda x: (x.confidence, self._match_strength_score(x.overall_match_strength)), 
                    reverse=True)
        
        return results
    
    def perform_enhanced_subsumption_analysis(self, 
                                            facts: List[Dict], 
                                            legal_rules: List[LegalRule],
                                            case_title: str = "Legal Analysis") -> Dict[str, Any]:
        """
        Perform comprehensive Phase 5A enhanced subsumption analysis
        
        Returns:
            Complete analysis with explicit reasoning, evidence chains, and gap analysis
        """
        if not ENHANCED_COMPONENTS_AVAILABLE:
            self.logger.warning("Enhanced components not available, falling back to basic analysis")
            basic_results = self.perform_subsumption(facts, legal_rules)
            return {"basic_results": basic_results, "enhanced_available": False}
        
        try:
            # Start evidence chain
            chain_id = self.evidence_builder.start_new_chain(case_title, "Subsumption Analysis")
            
            # Add facts as evidence
            fact_evidence_ids = self.evidence_builder.add_evidence_from_facts(facts)
            
            # Perform enhanced subsumption for each rule
            enhanced_results = []
            all_gaps = []
            
            for rule in legal_rules:
                # Convert rule to text for enhanced matcher
                rule_text = getattr(rule, 'rule_text', str(rule))
                rule_source = getattr(rule, 'source', 'unknown')
                
                # Perform enhanced subsumption matching
                subsumption_match = self.enhanced_matcher.perform_subsumption_analysis(
                    facts, rule_text, rule_source
                )
                
                # Build evidence chain for this subsumption
                self.evidence_builder.build_subsumption_chain(subsumption_match)
                
                enhanced_results.append(subsumption_match)
            
            # Analyze missing facts across all rules
            legal_issues = [{"issue_id": f"rule_{i}", "description": str(rule)} 
                          for i, rule in enumerate(legal_rules)]
            research_results = []  # Could be populated from RAG results
            
            # Import the analyze_fact_gaps function
            from .missing_facts_detector import analyze_fact_gaps
            gap_analysis = analyze_fact_gaps(
                facts, legal_issues, research_results, case_title
            )
            
            # Finalize evidence chain
            conclusion = self._generate_overall_conclusion(enhanced_results, gap_analysis)
            evidence_chain = self.evidence_builder.finalize_chain(conclusion)
            
            # Generate comprehensive report
            analysis_report = self._generate_enhanced_analysis_report(
                enhanced_results, evidence_chain, gap_analysis
            )
            
            return {
                "enhanced_available": True,
                "subsumption_matches": enhanced_results,
                "evidence_chain": evidence_chain,
                "gap_analysis": gap_analysis,
                "analysis_report": analysis_report,
                "overall_confidence": evidence_chain.overall_confidence,
                "critical_gaps": len(gap_analysis.critical_gaps),
                "recommendations": gap_analysis.recommendations
            }
            
        except Exception as e:
            self.logger.error(f"Enhanced subsumption analysis failed: {e}")
            # Fall back to basic analysis
            basic_results = self.perform_subsumption(facts, legal_rules)
            return {
                "enhanced_available": False,
                "basic_results": basic_results,
                "error": str(e)
            }
    
    def _generate_overall_conclusion(self, subsumption_matches: List[SubsumptionAnalysis], 
                                   gap_analysis: FactGapAnalysis) -> str:
        """Generate overall conclusion from subsumption analysis"""
        if not subsumption_matches:
            return "Ingen anvendelige regler identificeret baseret på tilgængelige fakta."
        
        # Find best matching rule
        best_match = max(subsumption_matches, key=lambda x: x.overall_confidence)
        
        conclusion = f"Baseret på analyse af {len(subsumption_matches)} juridiske regler:\n\n"
        
        if best_match.overall_confidence >= 0.8:
            conclusion += f"✅ STÆRK KONKLUSION (tillid: {best_match.overall_confidence:.1%})\n"
            conclusion += f"Regel fra {best_match.rule.law_source} finder klar anvendelse.\n"
        elif best_match.overall_confidence >= 0.6:
            conclusion += f"⚠️ MODERAT KONKLUSION (tillid: {best_match.overall_confidence:.1%})\n"
            conclusion += f"Regel fra {best_match.rule.law_source} finder sandsynligvis anvendelse.\n"
        else:
            conclusion += f"❓ USIKKER KONKLUSION (tillid: {best_match.overall_confidence:.1%})\n"
            conclusion += f"Anvendelse af regel fra {best_match.rule.law_source} er usikker.\n"
        
        # Add gap information
        if hasattr(gap_analysis, 'critical_gaps') and gap_analysis.critical_gaps:
            conclusion += f"\n🚨 KRITISKE MANGLER: {len(gap_analysis.critical_gaps)} fakta mangler for sikker afgørelse.\n"
        
        if hasattr(gap_analysis, 'overall_completeness') and gap_analysis.overall_completeness < 0.7:
            conclusion += f"\n📋 FAKTAFULDSTÆNDIGHED: {gap_analysis.overall_completeness:.1%} - yderligere information anbefales.\n"
        
        return conclusion
    
    def _generate_enhanced_analysis_report(self, subsumption_matches: List[SubsumptionAnalysis],
                                         evidence_chain: EvidenceChain,
                                         gap_analysis: FactGapAnalysis) -> str:
        """Generate comprehensive enhanced analysis report"""
        report = "# ENHANCED SUBSUMPTION ANALYSIS REPORT\n\n"
        
        # Executive Summary
        report += "## EXECUTIVE SUMMARY\n\n"
        report += f"**Analyserede regler:** {len(subsumption_matches)}\n"
        report += f"**Samlet evidenstillid:** {evidence_chain.overall_confidence:.1%}\n"
        report += f"**Faktafuldstændighed:** {getattr(gap_analysis, 'overall_completeness', 0.0):.1%}\n"
        report += f"**Kritiske mangler:** {len(getattr(gap_analysis, 'critical_gaps', []))}\n\n"
        
        # Detailed Subsumption Analysis
        report += "## DETALJERET SUBSUMTIONSANALYSE\n\n"
        for i, match in enumerate(subsumption_matches, 1):
            report += f"### Regel {i}: {match.rule.law_source}\n"
            report += f"**Tillid:** {match.overall_confidence:.1%}\n\n"
            
            if match.condition_matches:
                report += "**Opfyldte betingelser:**\n"
                for condition_match in match.condition_matches:
                    report += f"- {condition_match.condition.condition_text} "
                    report += f"(tillid: {condition_match.match_confidence:.1%})\n"
                report += "\n"
            
            if match.missing_conditions:
                report += "**Manglende betingelser:**\n"
                for missing in match.missing_conditions:
                    report += f"- {missing}\n"
                report += "\n"
            
            if match.explicit_conclusion:
                report += "**Konklusion:**\n"
                report += f"{match.explicit_conclusion}\n\n"
        
        # Evidence Chain Summary
        report += "## EVIDENSKÆDE\n\n"
        report += f"**Evidenselementer:** {len(getattr(evidence_chain, 'evidence_items', []))}\n"
        report += f"**Ræsonneringstrin:** {len(getattr(evidence_chain, 'reasoning_steps', []))}\n"
        report += f"**Samlet tillid:** {evidence_chain.overall_confidence:.1%}\n\n"
        
        # Gap Analysis
        missing_facts = getattr(gap_analysis, 'missing_facts', [])
        if missing_facts:
            report += "## FAKTAMANGELANALYSE\n\n"
            report += f"**Manglende fakta i alt:** {len(missing_facts)}\n"
            
            critical_gaps = getattr(gap_analysis, 'critical_gaps', [])
            if critical_gaps:
                report += f"**Kritiske mangler:** {len(critical_gaps)}\n"
                for gap in critical_gaps[:5]:  # Top 5
                    report += f"- {gap.description}\n"
                report += "\n"
        
        # Recommendations
        recommendations = getattr(gap_analysis, 'recommendations', [])
        if recommendations:
            report += "## ANBEFALINGER\n\n"
            for rec in recommendations:
                report += f"- {rec}\n"
            report += "\n"
        
        return report
    
    def _analyze_rule_application(self, facts: List[Dict], rule: LegalRule) -> SubsumptionResult:
        """Analyze how a specific rule applies to the facts"""
        
        # Match facts to rule elements
        fact_matches = []
        fulfilled_elements = []
        missing_elements = []
        
        for element in rule.elements:
            best_match = self._find_best_fact_match(facts, element)
            if best_match:
                fact_matches.append(best_match)
                if best_match.match_strength in [RuleMatchStrength.PERFECT, RuleMatchStrength.STRONG]:
                    fulfilled_elements.append(element)
                else:
                    missing_elements.append(element)
            else:
                missing_elements.append(element)
        
        # Determine overall match strength
        total_elements = len(rule.elements)
        fulfilled_count = len(fulfilled_elements)
        
        if fulfilled_count == total_elements:
            overall_strength = RuleMatchStrength.PERFECT
        elif fulfilled_count >= total_elements * 0.8:
            overall_strength = RuleMatchStrength.STRONG
        elif fulfilled_count >= total_elements * 0.6:
            overall_strength = RuleMatchStrength.MODERATE
        elif fulfilled_count >= total_elements * 0.3:
            overall_strength = RuleMatchStrength.WEAK
        else:
            overall_strength = RuleMatchStrength.NO_MATCH
        
        # Determine subsumption type
        subsumption_type = self._determine_subsumption_type(overall_strength, missing_elements)
        
        # Generate legal conclusion
        legal_conclusion = self._generate_legal_conclusion(rule, overall_strength, fulfilled_elements, missing_elements)
        
        # Build reasoning chain
        reasoning_chain = self._build_reasoning_chain(rule, fact_matches, fulfilled_elements, missing_elements)
        
        # Identify risk factors
        risk_factors = self._identify_risk_factors(rule, missing_elements, fact_matches)
        
        # Calculate confidence
        confidence = self._calculate_subsumption_confidence(overall_strength, fact_matches)
        
        return SubsumptionResult(
            rule=rule,
            subsumption_type=subsumption_type,
            overall_match_strength=overall_strength,
            confidence=confidence,
            fact_matches=fact_matches,
            fulfilled_elements=fulfilled_elements,
            missing_elements=missing_elements,
            legal_conclusion=legal_conclusion,
            reasoning_chain=reasoning_chain,
            alternative_interpretations=self._generate_alternatives(rule, facts),
            risk_factors=risk_factors
        )
    
    def _find_best_fact_match(self, facts: List[Dict], rule_element: str) -> Optional[FactRuleMatch]:
        """Find the best matching fact for a rule element"""
        best_match = None
        best_score = 0.0
        
        for fact in facts:
            fact_text = fact.get('content', '') or fact.get('text', '') or fact.get('value', '')
            
            # Debug logging
            if not fact_text:
                self.logger.debug(f"Empty fact text for fact: {fact}")
                continue
                continue
            
            # Calculate match score
            match_score, reasoning = self._calculate_fact_element_match(fact_text, rule_element)
            
            if match_score > best_score and match_score > 0.3:  # Minimum threshold
                match_strength = self._score_to_strength(match_score)
                
                best_match = FactRuleMatch(
                    fact_id=fact.get('id', ''),
                    fact_text=fact_text,
                    rule_element=rule_element,
                    match_strength=match_strength,
                    confidence=match_score,
                    reasoning=reasoning,
                    supporting_evidence=[fact_text],
                    gaps=self._identify_gaps(fact_text, rule_element)
                )
                best_score = match_score
        
        return best_match
    
    def _calculate_fact_element_match(self, fact_text: str, rule_element: str) -> Tuple[float, str]:
        """Calculate how well a fact matches a rule element with LLM enhancement"""
        fact_lower = fact_text.lower()
        element_lower = rule_element.lower()
        
        # Check if this is an LLM-generated intelligent condition (longer, more descriptive)
        if len(rule_element) > 20 and ' ' in rule_element:
            return self._llm_enhanced_fact_matching(fact_text, rule_element)
        
        # Traditional matching for simple regex patterns
        return self._traditional_fact_matching(fact_text, rule_element)
    
    def _llm_enhanced_fact_matching(self, fact_text: str, intelligent_condition: str) -> Tuple[float, str]:
        """Enhanced fact matching for LLM-generated intelligent conditions"""
        
        try:
            from ...rag_system.llm import LLMManager, LLMConfig
            llm_manager = LLMManager(config=LLMConfig(), verbose=False)
            
            # Create intelligent matching prompt
            prompt = f"""
Vurder om følgende fakta opfylder den juridiske betingelse:

**BETINGELSE:** {intelligent_condition}
**FAKTA:** {fact_text}

**OPGAVE:**
Vurder på en skala fra 0-100% hvor godt faktaen opfylder betingelsen.
Giv også en kort begrundelse.

**FORMAT:**
Score: [0-100]%
Begrundelse: [kort forklaring]

**EKSEMPEL:**
Score: 85%
Begrundelse: Faktaen opfylder betingelsen delvist, men mangler information om varighed.
"""
            
            response = llm_manager.generate_response(prompt)
            
            # Parse LLM response
            score = 0.0
            reasoning = "LLM analysis"
            
            for line in response.split('\n'):
                line = line.strip()
                if line.startswith('Score:'):
                    # Extract percentage
                    import re
                    score_match = re.search(r'(\d+)%', line)
                    if score_match:
                        score = float(score_match.group(1)) / 100.0
                elif line.startswith('Begrundelse:'):
                    reasoning = line.replace('Begrundelse:', '').strip()
            
            # Ensure score is within valid range
            score = max(0.0, min(1.0, score))
            
            self.logger.debug(f"LLM matching: {score:.2f} - {reasoning}")
            return score, f"LLM analysis: {reasoning}"
            
        except Exception as e:
            self.logger.error(f"LLM fact matching failed: {e}")
            # Fallback to traditional matching
            return self._traditional_fact_matching(fact_text, intelligent_condition)
    
    def _traditional_fact_matching(self, fact_text: str, rule_element: str) -> Tuple[float, str]:
        """Traditional fact matching method (fallback)"""
        fact_lower = fact_text.lower()
        element_lower = rule_element.lower()
        
        # Try enhanced cross-language matching first
        cross_lang_score = self._cross_language_matching(fact_text, rule_element)
        if cross_lang_score > 0.7:
            return cross_lang_score, f"Cross-language match: {cross_lang_score:.2f}"
        
        # Enhanced concept matching
        concept_score, concept_reasoning = self._enhanced_concept_matching(fact_text, rule_element)
        if concept_score > 0.6:
            return concept_score, concept_reasoning
        
        # Enhanced semantic similarity
        semantic_score = self._enhanced_semantic_similarity(fact_text, rule_element)
        if semantic_score > 0.5:
            return semantic_score, f"Semantic similarity: {semantic_score:.2f}"
        
        # Pattern matching
        pattern_score = self._enhanced_pattern_matching(fact_text, rule_element)
        if pattern_score > 0.4:
            return pattern_score, f"Pattern match: {pattern_score:.2f}"
        
        # Direct text matching
        if element_lower in fact_lower:
            return 0.95, f"Direct match: '{rule_element}' found in fact"
        
        return 0.0, "No significant match found"
    
    def _enhanced_concept_matching(self, fact_text: str, rule_element: str) -> Tuple[float, str]:
        """Enhanced concept matching with learning integration"""
        max_score = 0.0
        best_reasoning = "Ingen konceptmatch fundet"
        
        fact_lower = fact_text.lower()
        element_lower = rule_element.lower()
        
        # Check each legal concept
        for concept, terms in self.legal_concepts.items():
            for term in terms:
                term_lower = term.lower()
                
                # Direct match
                if term_lower in fact_lower and term_lower in element_lower:
                    score = 0.95
                    reasoning = f"Direkte konceptmatch: '{term}' i kategori '{concept}'"
                    if score > max_score:
                        max_score = score
                        best_reasoning = reasoning
                
                # Partial match
                elif term_lower in fact_lower or term_lower in element_lower:
                    score = 0.7
                    reasoning = f"Delvis konceptmatch: '{term}' i kategori '{concept}'"
                    if score > max_score:
                        max_score = score
                        best_reasoning = reasoning
        
        # NEW: Learning integration - detect new terms for approval
        if max_score < 0.5 and hasattr(self, 'concepts_loader'):
            self._detect_new_terms_for_learning(fact_text, rule_element)
        
        return max_score, best_reasoning
    
    def _detect_new_terms_for_learning(self, fact_text: str, rule_element: str) -> None:
        """Detect new terms that might need to be added to concepts"""
        try:
            if not hasattr(self, 'concepts_loader') or not self.concepts_loader.enable_learning:
                return
            
            # Extract potential legal terms from both fact and rule
            potential_terms = []
            
            # Simple term extraction - look for legal-sounding words
            import re
            legal_patterns = [
                r'\b\w*skat\w*\b',
                r'\b\w*pligt\w*\b', 
                r'\b\w*bopæl\w*\b',
                r'\b\w*indkomst\w*\b',
                r'\b\w*fradrag\w*\b'
            ]
            
            combined_text = f"{fact_text} {rule_element}"
            for pattern in legal_patterns:
                matches = re.findall(pattern, combined_text, re.IGNORECASE)
                potential_terms.extend(matches)
            
            # Check each potential term
            for term in set(potential_terms):
                if len(term) > 3:  # Skip very short terms
                    # Check if term is already known
                    concept = self.concepts_loader.get_concept_for_term(term, combined_text)
                    if concept is None:
                        self.logger.info(f"Detected potential new legal term: '{term}' in context: {combined_text[:100]}...")
            
        except Exception as e:
            self.logger.error(f"Error in term detection for learning: {e}")
    
    def _cross_language_matching(self, fact_text: str, rule_element: str) -> float:
        """Cross-language matching between Danish and English legal terms"""
        fact_lower = fact_text.lower()
        element_lower = rule_element.lower().rstrip('?')
        
        # Danish-English legal term mappings
        cross_lang_dict = {
            'personer': ['person', 'citizen', 'individual', 'people'],
            'bopæl': ['residence', 'domicile', 'home', 'address', 'residing'],
            'indkomst': ['income', 'earnings', 'salary', 'wages', 'revenue'],
            'skattepligt': ['tax liability', 'taxation', 'taxable', 'tax obligation'],
            'ophold': ['stay', 'residing', 'living', 'stationed', 'posted'],
            'arbejde': ['work', 'working', 'employment', 'job', 'assignment'],
            'udland': ['abroad', 'foreign', 'overseas', 'international'],
            'danmark': ['denmark', 'danish'],
            'periode': ['period', 'duration', 'time', 'months', 'years']
        }
        
        # Check Danish → English
        for danish_term, english_terms in cross_lang_dict.items():
            if danish_term in element_lower:
                for eng_term in english_terms:
                    if eng_term in fact_lower:
                        return 0.85  # High confidence for cross-language match
        
        # Check English → Danish (reverse)
        for danish_term, english_terms in cross_lang_dict.items():
            if danish_term in fact_lower:
                for eng_term in english_terms:
                    if eng_term in element_lower:
                        return 0.85
        
        return 0.0
    
    def _enhanced_semantic_similarity(self, text1: str, text2: str) -> float:
        """Enhanced semantic similarity with legal context"""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        # Basic word overlap
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        basic_score = len(intersection) / len(union) if union else 0.0
        
        # Enhanced with legal synonyms
        legal_synonyms = {
            'person': ['citizen', 'individual', 'people'],
            'residence': ['home', 'domicile', 'address'],
            'work': ['employment', 'job', 'assignment'],
            'denmark': ['danish'],
            'singapore': ['abroad', 'foreign']
        }
        
        enhanced_matches = 0
        for word1 in words1:
            for word2 in words2:
                if word1 == word2:
                    continue
                # Check synonyms
                for base_word, synonyms in legal_synonyms.items():
                    if (word1 == base_word and word2 in synonyms) or \
                       (word2 == base_word and word1 in synonyms):
                        enhanced_matches += 1
        
        # Combine basic and enhanced scores
        if enhanced_matches > 0:
            enhanced_score = enhanced_matches / max(len(words1), len(words2))
            return min(0.9, basic_score + enhanced_score * 0.3)
        
        return basic_score
    
    def _enhanced_pattern_matching(self, fact_text: str, rule_element: str) -> float:
        """Enhanced pattern-based matching with legal context"""
        fact_lower = fact_text.lower()
        element_lower = rule_element.lower().rstrip('?')
        
        # Enhanced legal patterns with cross-language support
        enhanced_patterns = [
            # Person patterns
            (['person', 'citizen', 'individual'], ['personer']),
            # Residence patterns  
            (['residence', 'home', 'domicile', 'residing'], ['bopæl', 'hjemsted']),
            # Income patterns
            (['income', 'salary', 'wages', 'earnings'], ['indkomst']),
            # Tax patterns
            (['tax', 'taxation', 'taxable'], ['skat', 'skattepligt']),
            # Location patterns
            (['denmark', 'danish'], ['danmark']),
            (['abroad', 'foreign', 'overseas'], ['udland']),
            # Time patterns
            (['months', 'period', 'duration'], ['måneder', 'periode'])
        ]
        
        for fact_patterns, element_patterns in enhanced_patterns:
            fact_match = any(pattern in fact_lower for pattern in fact_patterns)
            element_match = any(pattern in element_lower for pattern in element_patterns)
            
            if fact_match and element_match:
                return 0.7  # Good pattern match
        
        # Check for numerical patterns (months, years)
        import re
        if re.search(r'\d+\s*(month|year)', fact_lower) and 'periode' in element_lower:
            return 0.6
        
        return 0.0
    
    def _calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity between two texts"""
        # Simple word overlap-based similarity
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def _pattern_match_score(self, fact_text: str, rule_element: str) -> float:
        """Calculate pattern-based matching score"""
        fact_lower = fact_text.lower()
        element_lower = rule_element.lower()
        
        # Check for common legal patterns
        patterns = [
            (r'skatte?pligtig?', r'skat|pligt'),
            (r'bopæl|hjemsted', r'bor?|bolig|ophold'),
            (r'person|individ', r'person|fysisk'),
        ]
        
        for fact_pattern, element_pattern in patterns:
            if re.search(fact_pattern, fact_lower) and re.search(element_pattern, element_lower):
                return 0.7
        
        return 0.0
    
    def _score_to_strength(self, score: float) -> RuleMatchStrength:
        """Convert numerical score to match strength enum"""
        if score >= 0.9:
            return RuleMatchStrength.PERFECT
        elif score >= 0.7:
            return RuleMatchStrength.STRONG
        elif score >= 0.5:
            return RuleMatchStrength.MODERATE
        elif score >= 0.3:
            return RuleMatchStrength.WEAK
        else:
            return RuleMatchStrength.NO_MATCH
    
    def _determine_subsumption_type(self, strength: RuleMatchStrength, missing_elements: List[str]) -> SubsumptionType:
        """Determine the type of subsumption analysis"""
        if strength in [RuleMatchStrength.PERFECT, RuleMatchStrength.STRONG]:
            return SubsumptionType.DIRECT_APPLICATION
        elif strength == RuleMatchStrength.MODERATE:
            if missing_elements:
                return SubsumptionType.PARTIAL
            else:
                return SubsumptionType.DIRECT_APPLICATION
        elif strength == RuleMatchStrength.WEAK:
            return SubsumptionType.CONDITIONAL
        else:
            return SubsumptionType.NEGATIVE
    
    def _generate_legal_conclusion(self, rule: LegalRule, strength: RuleMatchStrength, 
                                 fulfilled: List[str], missing: List[str]) -> str:
        """Generate legal conclusion based on analysis"""
        rule_ref = f"{rule.law_source} {rule.paragraph}"
        
        if strength in [RuleMatchStrength.PERFECT, RuleMatchStrength.STRONG]:
            return f"{rule_ref} GÆLDER - alle væsentlige betingelser er opfyldt"
        elif strength == RuleMatchStrength.MODERATE:
            return f"{rule_ref} gælder DELVIST - nogle betingelser er opfyldt, men {len(missing)} mangler"
        elif strength == RuleMatchStrength.WEAK:
            return f"{rule_ref} gælder BETINGET - få betingelser er opfyldt"
        else:
            return f"{rule_ref} gælder IKKE - utilstrækkelige betingelser opfyldt"
    
    def _build_reasoning_chain(self, rule: LegalRule, matches: List[FactRuleMatch], 
                             fulfilled: List[str], missing: List[str]) -> List[str]:
        """Build reasoning chain for the conclusion"""
        chain = []
        rule_ref = f"{rule.law_source} {rule.paragraph}"
        
        chain.append(f"Analyserer anvendelsen af {rule_ref}")
        chain.append(f"Regel: {rule.rule_text}")
        
        if fulfilled:
            chain.append(f"Opfyldte betingelser: {', '.join(fulfilled)}")
            for match in matches:
                if match.match_strength in [RuleMatchStrength.PERFECT, RuleMatchStrength.STRONG]:
                    chain.append(f"  - {match.rule_element}: {match.reasoning}")
        
        if missing:
            chain.append(f"Manglende betingelser: {', '.join(missing)}")
        
        return chain
    
    def _identify_risk_factors(self, rule: LegalRule, missing: List[str], 
                             matches: List[FactRuleMatch]) -> List[str]:
        """Identify risk factors in the analysis"""
        risks = []
        
        if missing:
            risks.append(f"Manglende betingelser kan påvirke regelanvendelse: {', '.join(missing)}")
        
        weak_matches = [m for m in matches if m.match_strength == RuleMatchStrength.WEAK]
        if weak_matches:
            risks.append(f"Svage faktuelle matches: {len(weak_matches)} betingelser")
        
        if rule.exceptions:
            risks.append(f"Potentielle undtagelser: {', '.join(rule.exceptions)}")
        
        return risks
    
    def _generate_alternatives(self, rule: LegalRule, facts: List[Dict]) -> List[str]:
        """Generate alternative interpretations"""
        alternatives = []
        
        # Check for alternative legal characterizations
        fact_types = set(fact.get('fact_type', '') for fact in facts)
        
        if 'skattepligt' in fact_types:
            alternatives.append("Overvej begrænset vs. fuld skattepligt")
        
        if 'bopæl' in fact_types:
            alternatives.append("Vurder midlertidig vs. permanent bopæl")
        
        return alternatives
    
    def _identify_gaps(self, fact_text: str, rule_element: str) -> List[str]:
        """Identify gaps between fact and rule element"""
        gaps = []
        fact_lower = fact_text.lower()
        element_lower = rule_element.lower()
        
        # Common legal element gaps
        if 'bopæl' in element_lower and 'bopæl' not in fact_lower:
            gaps.append("Mangler eksplicit bopælsbekræftelse")
        
        if 'person' in element_lower and 'person' not in fact_lower:
            gaps.append("Mangler bekræftelse af personlig status")
        
        return gaps
    
    def _calculate_subsumption_confidence(self, strength: RuleMatchStrength, 
                                        matches: List[FactRuleMatch]) -> float:
        """Calculate confidence for subsumption result"""
        strength_scores = {
            RuleMatchStrength.PERFECT: 1.0,
            RuleMatchStrength.STRONG: 0.8,
            RuleMatchStrength.MODERATE: 0.6,
            RuleMatchStrength.WEAK: 0.4,
            RuleMatchStrength.NO_MATCH: 0.0
        }
        
        base_confidence = strength_scores.get(strength, 0.0)
        
        if matches:
            match_confidences = [match.confidence for match in matches]
            avg_match_confidence = sum(match_confidences) / len(match_confidences)
            return (base_confidence + avg_match_confidence) / 2
        
        return base_confidence
    
    def _match_strength_score(self, strength: RuleMatchStrength) -> float:
        """Convert match strength to numerical score for sorting"""
        scores = {
            RuleMatchStrength.PERFECT: 1.0,
            RuleMatchStrength.STRONG: 0.8,
            RuleMatchStrength.MODERATE: 0.6,
            RuleMatchStrength.WEAK: 0.4,
            RuleMatchStrength.NO_MATCH: 0.0
        }
        return scores.get(strength, 0.0)
    
    def extract_rules_from_research(self, research_results: List[Dict]) -> List[LegalRule]:
        """Extract legal rules from research results with LLM enhancement"""
        rules = []
        
        # Check if we should use LLM for enhanced rule extraction
        use_llm_enhancement = True  # Can be configured
        
        for i, result in enumerate(research_results):
            content = result.get('content', '')
            if not content:
                continue
            
            # Extract paragraph reference
            paragraph = self._extract_paragraph_reference(content)
            if not paragraph:
                continue
            
            law_source = result.get('law_source', 'Unknown')
            
            if use_llm_enhancement:
                # Use LLM to create intelligent rule conditions
                enhanced_elements = self._llm_extract_intelligent_conditions(content, law_source, paragraph)
                elements = enhanced_elements if enhanced_elements else self._extract_rule_elements(content)
            else:
                # Traditional rule extraction
                elements = self._extract_rule_elements(content)
            
            conditions = self._extract_conditions(content)
            exceptions = self._extract_exceptions(content)
            consequences = self._extract_consequences(content)
            
            # Create rule
            rule = LegalRule(
                rule_id=f"extracted_rule_{i}",
                law_source=law_source,
                paragraph=paragraph,
                rule_text=content[:200] + "..." if len(content) > 200 else content,
                elements=elements,
                conditions=conditions,
                exceptions=exceptions,
                consequences=consequences,
                confidence=result.get('relevance_score', 0.5),
                source_metadata={'source': 'research_extraction', 'index': i, 'llm_enhanced': use_llm_enhancement}
            )
            
            rules.append(rule)
        
        return rules
    
    def _llm_extract_intelligent_conditions(self, content: str, law_source: str, paragraph: str) -> List[str]:
        """Use LLM to extract intelligent legal conditions instead of regex patterns"""
        
        try:
            from ...rag_system.llm import LLMManager, LLMConfig
            llm_manager = LLMManager(config=LLMConfig(), verbose=False)
            
            # Create intelligent prompt for condition extraction
            prompt = f"""
Analyser følgende juridiske regel og identificer præcise betingelser:

**REGEL:** {law_source} {paragraph}
**TEKST:** {content[:800]}

**OPGAVE:** 
Identificer alle specifikke betingelser der skal være opfyldt for at reglen gælder.
Fokuser på faktiske elementer der kan verificeres.

**EKSEMPEL OUTPUT:**
- "Person med dansk statsborgerskab eller bopæl"
- "Har indkomst fra arbejde eller investering"  
- "Opholder sig i udlandet midlertidigt"
- "Bevarer tilknytning til Danmark"

**RETURNER:** Kun betingelserne som punktliste, ingen forklaring.
"""
            
            response = llm_manager.generate_response(prompt)
            
            # Parse LLM response to extract conditions
            conditions = []
            for line in response.split('\n'):
                line = line.strip()
                if line.startswith('-') or line.startswith('•'):
                    condition = line.lstrip('-•').strip().strip('"')
                    if condition and len(condition) > 5:  # Minimum length check
                        conditions.append(condition)
            
            if conditions:
                self.logger.info(f"LLM extracted {len(conditions)} intelligent conditions for {paragraph}")
                return conditions
            else:
                self.logger.warning(f"LLM returned no valid conditions for {paragraph}")
                return []
                
        except Exception as e:
            self.logger.error(f"LLM condition extraction failed: {e}")
            return []
    
    def _extract_paragraph_reference(self, text: str) -> str:
        """Extract paragraph reference from text"""
        paragraph_patterns = [r'§\s*\d+[a-zA-Z]*(?:\s*stk\.\s*\d+)?(?:\s*nr\.\s*\d+)?']
        
        for pattern in paragraph_patterns:
            match = re.search(pattern, text)
            if match:
                return match.group()
        
        return ""
    
    def _extract_rule_elements(self, text: str) -> List[str]:
        """Extract rule elements from text"""
        elements = []
        
        # Look for common legal elements
        element_patterns = [
            r'personer?',
            r'bopæl',
            r'hjemsted',
            r'indkomst',
            r'skattepligt',
            r'fradrag'
        ]
        
        for pattern in element_patterns:
            if re.search(pattern, text.lower()):
                elements.append(pattern)
        
        return elements
    
    def _extract_conditions(self, text: str) -> List[str]:
        """Extract conditions from rule text"""
        conditions = []
        
        for pattern_group in self.rule_patterns['conditional_patterns']:
            matches = re.findall(pattern_group, text.lower())
            for match in matches:
                if isinstance(match, tuple):
                    conditions.extend(match)
                else:
                    conditions.append(match)
        
        return conditions
    
    def _extract_exceptions(self, text: str) -> List[str]:
        """Extract exceptions from rule text"""
        exceptions = []
        
        for pattern in self.rule_patterns['exception_patterns']:
            matches = re.findall(pattern, text.lower())
            exceptions.extend(matches)
        
        return exceptions
    
    def _extract_consequences(self, text: str) -> List[str]:
        """Extract legal consequences from rule text"""
        consequences = []
        
        consequence_indicators = [
            'er skattepligtig', 'skal betale', 'har ret til',
            'kan fratrække', 'omfattes af'
        ]
        
        for indicator in consequence_indicators:
            if indicator in text.lower():
                consequences.append(indicator)
        
        return consequences