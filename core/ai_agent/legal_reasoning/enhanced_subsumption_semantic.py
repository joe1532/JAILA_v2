# Enhanced Subsumption System - Phase 5A with Semantic Matching
"""
Phase 5A Enhanced Subsumption - SEMANTIC VERSION

FORBEDRINGER OVER BASIC VERSION:
✅ Semantisk matching via embeddings i stedet for string matching
✅ Juridisk begrebsforståelse med synonymer og omskrivninger  
✅ Implicit condition detection for komplekse paragraffer
✅ Cosine similarity scoring mellem regel-betingelser og fakta
✅ Kontekstuel forståelse af juridiske krav
✅ Robust håndtering af sproglig variation

TEKNISK APPROACH:
- OpenAI Embeddings for semantisk matching
- Juridisk synonym-database 
- Implicit condition inference
- Multi-level confidence scoring
- Contextual rule interpretation
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any, Set, Union
from enum import Enum
import re
import logging
import json
import numpy as np
from datetime import datetime

# Semantic matching imports
try:
    import openai
    from sklearn.metrics.pairwise import cosine_similarity
    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False
    logging.warning("Semantic matching dependencies not available - falling back to basic matching")

# Import fra eksisterende modules
try:
    from .legal_types import LegalRule, RuleMatchStrength, SubsumptionType
except ImportError:
    @dataclass
    class LegalRule:
        rule_id: str
        law_source: str
        paragraph: str
        rule_text: str
        elements: List[str] = field(default_factory=list)

# =============================================================================
# ENHANCED DATA STRUCTURES
# =============================================================================

@dataclass
class SemanticMatch:
    """Semantic matching result with detailed scoring"""
    fact_text: str
    rule_condition: str
    semantic_score: float
    keyword_score: float
    combined_score: float
    matched_concepts: List[str]
    reasoning: str
    confidence_level: str

@dataclass
class ImplicitCondition:
    """Detected implicit legal condition"""
    condition_text: str
    source_paragraph: str
    confidence: float
    legal_basis: str
    required_facts: List[str]

@dataclass
class SemanticSubsumptionResult:
    """Enhanced result with semantic analysis"""
    # Basic results
    rule_reference: str
    overall_confidence: float
    explicit_conclusion: str
    
    # Semantic enhancements
    semantic_matches: List[SemanticMatch]
    implicit_conditions: List[ImplicitCondition]
    synonym_mappings: Dict[str, List[str]]
    
    # Evidence and gaps
    evidence_chains: List[Dict[str, Any]]
    missing_facts: List[Dict[str, Any]]
    
    # Analysis outputs
    structured_analysis: str
    semantic_reasoning: str
    
    # Metadata
    analysis_timestamp: datetime = field(default_factory=datetime.now)
    processing_time: float = 0.0

class SemanticSubsumptionSystem:
    """
    SEMANTIC-ENHANCED Phase 5A System
    
    KEY IMPROVEMENTS:
    ✅ Embeddings-based fact-to-rule matching
    ✅ Juridisk synonym detection
    ✅ Implicit condition inference  
    ✅ Contextual legal understanding
    ✅ Robust semantic scoring
    """
    
    def __init__(self, openai_api_key: Optional[str] = None):
        self.logger = logging.getLogger(__name__)
        
        # Initialize embeddings
        if SEMANTIC_AVAILABLE and openai_api_key:
            openai.api_key = openai_api_key
            self.embeddings_enabled = True
        else:
            self.embeddings_enabled = False
            self.logger.warning("Semantic matching disabled - using fallback string matching")
        
        # Load enhanced legal knowledge
        self.legal_synonyms = self._load_legal_synonyms()
        self.implicit_conditions_db = self._load_implicit_conditions()
        self.semantic_patterns = self._load_semantic_patterns()
        self.context_rules = self._load_context_rules()
        
        # Embedding cache for performance
        self.embedding_cache = {}
        
    # =========================================================================
    # MAIN SEMANTIC ANALYSIS METHOD
    # =========================================================================
    
    def analyze_semantic_subsumption(self, 
                                   facts: List[Dict[str, Any]], 
                                   rule: Union[LegalRule, Dict[str, Any]],
                                   case_title: str = "Semantic Analysis") -> SemanticSubsumptionResult:
        """
        Complete semantic-enhanced subsumption analysis
        
        SEMANTIC ENHANCEMENTS:
        ✅ Embeddings-based matching
        ✅ Synonym detection
        ✅ Implicit condition inference
        ✅ Contextual understanding
        """
        start_time = datetime.now()
        
        # Step 1: Process inputs with semantic enhancement
        processed_facts = self._process_facts_semantic(facts)
        processed_rule = self._process_rule_semantic(rule)
        
        # Step 2: Extract explicit AND implicit conditions
        explicit_conditions = self._extract_explicit_conditions(processed_rule)
        implicit_conditions = self._detect_implicit_conditions(processed_rule)
        all_conditions = explicit_conditions + [ic.condition_text for ic in implicit_conditions]
        
        # Step 3: Semantic fact-to-rule matching
        semantic_matches = self._perform_semantic_matching(processed_facts, all_conditions)
        
        # Step 4: Build evidence chains with semantic reasoning
        evidence_chains = self._build_semantic_evidence_chains(semantic_matches)
        
        # Step 5: Detect missing facts with semantic awareness
        missing_facts = self._detect_missing_facts_semantic(semantic_matches, processed_rule, implicit_conditions)
        
        # Step 6: Calculate semantic confidence
        overall_confidence = self._calculate_semantic_confidence(semantic_matches, missing_facts)
        
        # Step 7: Generate semantic conclusion
        explicit_conclusion = self._generate_semantic_conclusion(processed_rule, semantic_matches, missing_facts)
        
        # Step 8: Create enhanced analysis
        structured_analysis = self._create_semantic_analysis(
            processed_rule, semantic_matches, evidence_chains, missing_facts, implicit_conditions
        )
        
        # Step 9: Generate semantic reasoning explanation
        semantic_reasoning = self._generate_semantic_reasoning(
            semantic_matches, implicit_conditions, missing_facts
        )
        
        # Generate synonym mappings used
        synonym_mappings = self._extract_used_synonyms(semantic_matches)
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return SemanticSubsumptionResult(
            rule_reference=f"{processed_rule.get('source', '')} {processed_rule.get('paragraph', '')}",
            overall_confidence=overall_confidence,
            explicit_conclusion=explicit_conclusion,
            semantic_matches=semantic_matches,
            implicit_conditions=implicit_conditions,
            synonym_mappings=synonym_mappings,
            evidence_chains=evidence_chains,
            missing_facts=missing_facts,
            structured_analysis=structured_analysis,
            semantic_reasoning=semantic_reasoning,
            processing_time=processing_time
        )
    
    # =========================================================================
    # SEMANTIC MATCHING METHODS
    # =========================================================================
    
    def _perform_semantic_matching(self, facts: List[Dict], conditions: List[str]) -> List[SemanticMatch]:
        """Perform semantic matching between facts and conditions"""
        semantic_matches = []
        
        for condition in conditions:
            for fact in facts:
                # Get semantic score
                semantic_score = self._calculate_semantic_similarity(fact['content'], condition)
                
                # Get keyword score (fallback)
                keyword_score = self._calculate_keyword_similarity(fact['content'], condition)
                
                # Combine scores intelligently
                combined_score = self._combine_scores(semantic_score, keyword_score)
                
                if combined_score > 0.3:  # Threshold for relevance
                    # Find matched concepts
                    matched_concepts = self._find_matched_concepts(fact['content'], condition)
                    
                    # Generate reasoning
                    reasoning = self._explain_semantic_match(fact['content'], condition, semantic_score, keyword_score, matched_concepts)
                    
                    # Determine confidence level
                    confidence_level = self._determine_confidence_level(combined_score)
                    
                    semantic_match = SemanticMatch(
                        fact_text=fact['content'],
                        rule_condition=condition,
                        semantic_score=semantic_score,
                        keyword_score=keyword_score,
                        combined_score=combined_score,
                        matched_concepts=matched_concepts,
                        reasoning=reasoning,
                        confidence_level=confidence_level
                    )
                    semantic_matches.append(semantic_match)
        
        # Sort by combined score
        semantic_matches.sort(key=lambda x: x.combined_score, reverse=True)
        
        return semantic_matches
    
    def _calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity using embeddings"""
        if not self.embeddings_enabled:
            return 0.0
        
        try:
            # Get embeddings (with caching)
            emb1 = self._get_embedding(text1)
            emb2 = self._get_embedding(text2)
            
            # Calculate cosine similarity
            similarity = cosine_similarity([emb1], [emb2])[0][0]
            
            return max(0.0, similarity)  # Ensure non-negative
            
        except Exception as e:
            self.logger.warning(f"Semantic similarity calculation failed: {e}")
            return 0.0
    
    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for text with caching"""
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        
        try:
            response = openai.embeddings.create(
                model="text-embedding-3-small",
                input=text
            )
            embedding = np.array(response.data[0].embedding)
            
            # Cache for future use
            self.embedding_cache[text] = embedding
            
            return embedding
            
        except Exception as e:
            self.logger.error(f"Failed to get embedding for: {text[:50]}... Error: {e}")
            return np.zeros(1536)  # Default embedding size
    
    def _calculate_keyword_similarity(self, text1: str, text2: str) -> float:
        """Enhanced keyword similarity with legal synonyms"""
        text1_lower = text1.lower()
        text2_lower = text2.lower()
        
        # Direct word matching
        words1 = set(text1_lower.split())
        words2 = set(text2_lower.split())
        direct_overlap = len(words1 & words2) / max(len(words1 | words2), 1)
        
        # Synonym matching
        synonym_score = 0.0
        for word1 in words1:
            for concept, synonyms in self.legal_synonyms.items():
                if word1 in synonyms:
                    for word2 in words2:
                        if word2 in synonyms:
                            synonym_score += 0.8  # High score for synonym matches
        
        synonym_score = min(1.0, synonym_score / max(len(words1), 1))
        
        # Combine scores
        return max(direct_overlap, synonym_score * 0.9)
    
    def _combine_scores(self, semantic_score: float, keyword_score: float) -> float:
        """Intelligently combine semantic and keyword scores"""
        if semantic_score > 0.1:  # If we have good semantic signal
            return 0.7 * semantic_score + 0.3 * keyword_score
        else:  # Fall back to keyword matching
            return keyword_score
    
    # =========================================================================
    # IMPLICIT CONDITION DETECTION
    # =========================================================================
    
    def _detect_implicit_conditions(self, rule: Dict) -> List[ImplicitCondition]:
        """Detect implicit conditions in legal rules"""
        implicit_conditions = []
        
        rule_text = rule['text'].lower()
        paragraph = rule.get('paragraph', '')
        
        # Check against known implicit conditions database
        for pattern, condition_info in self.implicit_conditions_db.items():
            if pattern in rule_text or pattern in paragraph:
                implicit_condition = ImplicitCondition(
                    condition_text=condition_info['condition'],
                    source_paragraph=paragraph,
                    confidence=condition_info['confidence'],
                    legal_basis=condition_info['basis'],
                    required_facts=condition_info['required_facts']
                )
                implicit_conditions.append(implicit_condition)
        
        # Special handling for § 33A
        if '33' in paragraph and 'a' in paragraph.lower():
            if 'udland' in rule_text or 'udenlandsk' in rule_text:
                implicit_conditions.append(ImplicitCondition(
                    condition_text="Arbejde udført i udlandet",
                    source_paragraph=paragraph,
                    confidence=0.95,
                    legal_basis="§ 33A kræver udenlandsk arbejdsudførelse",
                    required_facts=["arbejde_lokation", "udenlandsk_aktivitet"]
                ))
        
        return implicit_conditions
    
    # =========================================================================
    # ENHANCED KNOWLEDGE BASES
    # =========================================================================
    
    def _load_legal_synonyms(self) -> Dict[str, List[str]]:
        """Load comprehensive legal synonym mappings"""
        return {
            'bopæl': [
                'bopæl', 'hjemsted', 'fast bolig', 'opholdssted', 'bolig', 
                'domicil', 'adresse', 'residens', 'opholdsted', 'hjem',
                'fast bopæl', 'sædvanlig bopæl', 'primær bolig'
            ],
            'arbejde': [
                'arbejde', 'beskæftigelse', 'job', 'erhverv', 'virksomhed',
                'aktivitet', 'udførelse', 'opgaver', 'funktion', 'stilling',
                'tjeneste', 'ydelse', 'arbejdsopgaver', 'erhvervsaktivitet'
            ],
            'udland': [
                'udland', 'udenlandsk', 'international', 'fremmed land',
                'ikke-dansk', 'uden for Danmark', 'udenfor DK', 'tredje land',
                'udlandet', 'ikke Danmark', 'anden stat', 'foreign'
            ],
            'person': [
                'person', 'fysisk person', 'individ', 'skatteyder', 'borger',
                'enkeltperson', 'privatperson', 'natural person', 'human'
            ],
            'periode': [
                'periode', 'tidsrum', 'varighed', 'tid', 'interval',
                'tidsperiode', 'span', 'fase', 'duration', 'timeframe'
            ],
            'ophold': [
                'ophold', 'opholder sig', 'tilstedeværelse', 'vær', 'befinde sig',
                'være til stede', 'være', 'stay', 'presence', 'residing'
            ]
        }
    
    def _load_implicit_conditions(self) -> Dict[str, Dict[str, Any]]:
        """Load database of implicit legal conditions"""
        return {
            '§ 33a': {
                'condition': 'Arbejde udført i udlandet',
                'confidence': 0.95,
                'basis': '§ 33A er specifikt om udenlandsk arbejde',
                'required_facts': ['arbejde_lokation', 'udenlandsk_element']
            },
            'udlandslempelse': {
                'condition': 'Dobbeltbeskatningsoverenskomst eksisterer',
                'confidence': 0.85,
                'basis': 'Udlandslempelse forudsætter DBO',
                'required_facts': ['dbo_eksistens', 'relevant_land']
            },
            'fuld skattepligt': {
                'condition': 'Bopæl eller sædvanligt ophold i Danmark',
                'confidence': 0.90,
                'basis': 'Grundlæggende skattepligtsbestemmelse',
                'required_facts': ['bopæl_status', 'ophold_varighed']
            },
            'pendler': {
                'condition': 'Daglig tilbagevenden til bopæl',
                'confidence': 0.80,
                'basis': 'Pendlerbestemmelser forudsætter daglig transport',
                'required_facts': ['transport_mønster', 'afstand']
            }
        }
    
    def _load_semantic_patterns(self) -> Dict[str, List[str]]:
        """Load semantic patterns for better understanding"""
        return {
            'location_indicators': [
                'i Danmark', 'her i landet', 'dansk', 'DK', 'Danmark',
                'i udlandet', 'udenlandsk', 'fremmed land', 'tredje land'
            ],
            'work_indicators': [
                'arbejder', 'beskæftiget', 'udfører arbejde', 'ansat',
                'selvstændig', 'virksomhed', 'erhverv', 'job'
            ],
            'time_indicators': [
                'dagligt', 'hver dag', 'permanent', 'midlertidigt',
                'i måneder', 'årligt', 'periode', 'varighed'
            ],
            'residence_indicators': [
                'bor', 'har bopæl', 'opholder sig', 'residerer',
                'hjemsted', 'fast bolig', 'adresse'
            ]
        }
    
    def _load_context_rules(self) -> Dict[str, Dict[str, Any]]:
        """Load contextual interpretation rules"""
        return {
            '§33A': {
                'context': 'international_work_relief',
                'implicit_requirements': [
                    'work_performed_abroad',
                    'danish_tax_resident',
                    'income_from_foreign_work'
                ],
                'common_scenarios': [
                    'business_trips',
                    'foreign_assignments',
                    'cross_border_commuting',
                    'international_projects'
                ]
            }
        }
    
    # =========================================================================
    # HELPER METHODS
    # =========================================================================
    
    def _process_facts_semantic(self, facts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process facts with semantic enhancement"""
        processed = []
        for fact in facts:
            fact_text = fact.get('text', fact.get('content', ''))
            
            enhanced_fact = {
                'content': fact_text,
                'source': fact.get('source_document', 'Unknown'),
                'confidence': fact.get('confidence', 0.5),
                'fact_type': fact.get('fact_type', 'general'),
                'legal_relevance': self._assess_semantic_relevance(fact_text),
                'position': fact.get('metadata', {}).get('position', 0),
                'semantic_concepts': self._extract_semantic_concepts(fact_text)
            }
            processed.append(enhanced_fact)
        return processed
    
    def _process_rule_semantic(self, rule: Union[LegalRule, Dict[str, Any]]) -> Dict[str, Any]:
        """Process rule with semantic enhancement"""
        if hasattr(rule, 'rule_text'):
            rule_dict = {
                'text': rule.rule_text,
                'source': rule.law_source,
                'paragraph': rule.paragraph,
                'elements': getattr(rule, 'elements', [])
            }
        else:
            rule_dict = {
                'text': rule.get('text', rule.get('rule_text', '')),
                'source': rule.get('source', rule.get('law_source', 'Unknown')),
                'paragraph': rule.get('paragraph', ''),
                'elements': rule.get('elements', [])
            }
        
        # Add semantic enhancements
        rule_dict['semantic_concepts'] = self._extract_semantic_concepts(rule_dict['text'])
        rule_dict['context_type'] = self._determine_rule_context(rule_dict)
        
        return rule_dict
    
    def _assess_semantic_relevance(self, text: str) -> float:
        """Assess legal relevance using semantic understanding"""
        text_lower = text.lower()
        relevance_score = 0.0
        
        # Check for legal concepts with semantic awareness
        for concept, synonyms in self.legal_synonyms.items():
            for synonym in synonyms:
                if synonym in text_lower:
                    relevance_score += 0.15
        
        # Check for legal patterns
        for pattern_type, patterns in self.semantic_patterns.items():
            for pattern in patterns:
                if pattern in text_lower:
                    relevance_score += 0.1
        
        return min(1.0, relevance_score)
    
    def _extract_semantic_concepts(self, text: str) -> List[str]:
        """Extract legal concepts from text"""
        concepts = []
        text_lower = text.lower()
        
        for concept, synonyms in self.legal_synonyms.items():
            if any(synonym in text_lower for synonym in synonyms):
                concepts.append(concept)
        
        return concepts
    
    def _find_matched_concepts(self, fact_text: str, condition: str) -> List[str]:
        """Find which legal concepts matched between fact and condition"""
        fact_concepts = self._extract_semantic_concepts(fact_text)
        condition_concepts = self._extract_semantic_concepts(condition)
        
        return list(set(fact_concepts) & set(condition_concepts))
    
    def _explain_semantic_match(self, fact_text: str, condition: str, 
                               semantic_score: float, keyword_score: float, 
                               matched_concepts: List[str]) -> str:
        """Generate explanation for semantic match"""
        if semantic_score > 0.7:
            explanation = f"Strong semantic match (similarity: {semantic_score:.2f})"
        elif semantic_score > 0.4:
            explanation = f"Moderate semantic match (similarity: {semantic_score:.2f})"
        elif keyword_score > 0.6:
            explanation = f"Keyword-based match (score: {keyword_score:.2f})"
        else:
            explanation = f"Weak match (combined score: {max(semantic_score, keyword_score):.2f})"
        
        if matched_concepts:
            explanation += f" - Matched concepts: {', '.join(matched_concepts)}"
        
        return explanation
    
    def _determine_confidence_level(self, score: float) -> str:
        """Determine confidence level from score"""
        if score >= 0.8:
            return "HIGH"
        elif score >= 0.6:
            return "MEDIUM"
        elif score >= 0.4:
            return "LOW"
        else:
            return "VERY_LOW"
    
    def _determine_rule_context(self, rule: Dict) -> str:
        """Determine the context type of a rule"""
        paragraph = rule.get('paragraph', '').lower()
        text = rule.get('text', '').lower()
        
        if '33' in paragraph and 'a' in paragraph:
            return 'international_work_relief'
        elif 'bopæl' in text or 'hjemsted' in text:
            return 'residence_taxation'
        elif 'pendler' in text:
            return 'cross_border_commuting'
        else:
            return 'general_taxation'
    
    # =========================================================================
    # ENHANCED ANALYSIS METHODS
    # =========================================================================
    
    def _extract_explicit_conditions(self, rule: Dict) -> List[str]:
        """Extract explicit conditions with better parsing"""
        conditions = []
        rule_text = rule['text'].lower()
        
        # Enhanced condition detection
        context_type = rule.get('context_type', 'general')
        
        if context_type == 'international_work_relief':
            conditions.extend([
                "Person med dansk skattepligt",
                "Arbejde udført i udlandet",
                "Beskatning i arbejdslandet",
                "Udenlandsk arbejdsindkomst"
            ])
        elif context_type == 'residence_taxation':
            conditions.extend([
                "Bopæl eller hjemsted i Danmark",
                "Sædvanligt ophold i Danmark"
            ])
        
        # Fallback to basic parsing
        if not conditions:
            if 'person' in rule_text or 'skatteyder' in rule_text:
                conditions.append("Person/skatteyder identification")
            if 'bopæl' in rule_text or 'hjemsted' in rule_text:
                conditions.append("Bopæl/hjemsted requirement")
            if 'arbejde' in rule_text or 'beskæftigelse' in rule_text:
                conditions.append("Arbejde/beskæftigelse requirement")
        
        return conditions if conditions else ["General rule application"]
    
    def _build_semantic_evidence_chains(self, semantic_matches: List[SemanticMatch]) -> List[Dict[str, Any]]:
        """Build evidence chains with semantic reasoning"""
        chains = []
        
        # Group matches by condition
        condition_groups = {}
        for match in semantic_matches:
            condition = match.rule_condition
            if condition not in condition_groups:
                condition_groups[condition] = []
            condition_groups[condition].append(match)
        
        # Build chains for top matches per condition
        for condition, matches in condition_groups.items():
            top_matches = sorted(matches, key=lambda m: m.combined_score, reverse=True)[:2]
            
            for i, match in enumerate(top_matches):
                chain = {
                    'chain_id': f"semantic_chain_{len(chains) + 1}",
                    'source_fact': match.fact_text[:100] + "..." if len(match.fact_text) > 100 else match.fact_text,
                    'target_condition': condition,
                    'semantic_score': match.semantic_score,
                    'keyword_score': match.keyword_score,
                    'combined_score': match.combined_score,
                    'matched_concepts': match.matched_concepts,
                    'confidence_level': match.confidence_level,
                    'reasoning_steps': [
                        f"1. Fact extracted: '{match.fact_text[:50]}...'",
                        f"2. Target condition: '{condition}'",
                        f"3. Semantic similarity: {match.semantic_score:.3f}",
                        f"4. Keyword matching: {match.keyword_score:.3f}",
                        f"5. Combined score: {match.combined_score:.3f}",
                        f"6. Confidence: {match.confidence_level}",
                        f"7. Reasoning: {match.reasoning}"
                    ]
                }
                chains.append(chain)
        
        return chains
    
    def _detect_missing_facts_semantic(self, semantic_matches: List[SemanticMatch], 
                                     rule: Dict, implicit_conditions: List[ImplicitCondition]) -> List[Dict[str, Any]]:
        """Detect missing facts with semantic awareness"""
        missing_facts = []
        
        # Check coverage of explicit conditions
        covered_conditions = set(match.rule_condition for match in semantic_matches if match.combined_score > 0.5)
        
        all_conditions = self._extract_explicit_conditions(rule)
        all_conditions.extend([ic.condition_text for ic in implicit_conditions])
        
        for condition in all_conditions:
            if condition not in covered_conditions:
                missing_fact = {
                    'description': f"Insufficient evidence for: {condition}",
                    'severity': "HIGH",
                    'condition_type': "explicit" if condition in self._extract_explicit_conditions(rule) else "implicit",
                    'semantic_gap': True,
                    'suggested_synonyms': self._get_synonyms_for_condition(condition),
                    'alternative_phrasings': self._get_alternative_phrasings(condition)
                }
                missing_facts.append(missing_fact)
        
        return missing_facts
    
    def _calculate_semantic_confidence(self, semantic_matches: List[SemanticMatch], 
                                     missing_facts: List[Dict]) -> float:
        """Calculate confidence with semantic weighting"""
        if not semantic_matches:
            return 0.0
        
        # Weight high-quality semantic matches more
        weighted_scores = []
        for match in semantic_matches:
            weight = 1.0
            if match.semantic_score > 0.6:
                weight = 1.5  # Boost for good semantic matches
            elif match.keyword_score > 0.7 and match.semantic_score < 0.3:
                weight = 0.8  # Slight penalty for keyword-only matches
            
            weighted_scores.append(match.combined_score * weight)
        
        avg_weighted_score = sum(weighted_scores) / len(weighted_scores)
        
        # Penalty for missing facts
        critical_missing = len([f for f in missing_facts if f.get('severity') == 'HIGH'])
        missing_penalty = critical_missing * 0.15
        
        return max(0.0, min(1.0, avg_weighted_score - missing_penalty))
    
    def _generate_semantic_conclusion(self, rule: Dict, semantic_matches: List[SemanticMatch], 
                                    missing_facts: List[Dict]) -> str:
        """Generate conclusion with semantic reasoning"""
        rule_ref = f"{rule['source']} {rule['paragraph']}"
        confidence = self._calculate_semantic_confidence(semantic_matches, missing_facts)
        
        # Count high-quality matches
        strong_matches = len([m for m in semantic_matches if m.combined_score > 0.7])
        semantic_matches_count = len([m for m in semantic_matches if m.semantic_score > 0.5])
        
        if confidence >= 0.8 and strong_matches >= 2:
            return f"{rule_ref} GÆLDER med høj semantisk tillid ({confidence:.2f}) - {strong_matches} stærke matches, {semantic_matches_count} semantiske matches"
        elif confidence >= 0.6:
            return f"{rule_ref} gælder SANDSYNLIGVIS ({confidence:.2f}) - god semantisk støtte, men nogle gaps"
        elif confidence >= 0.4:
            return f"{rule_ref} gælder DELVIST ({confidence:.2f}) - begrænset semantisk evidens"
        else:
            return f"{rule_ref} gælder IKKE ({confidence:.2f}) - utilstrækkelig semantisk støtte"
    
    def _create_semantic_analysis(self, rule: Dict, semantic_matches: List[SemanticMatch],
                                evidence_chains: List[Dict], missing_facts: List[Dict],
                                implicit_conditions: List[ImplicitCondition]) -> str:
        """Create structured analysis with semantic insights"""
        analysis = []
        
        analysis.append("# 📊 Phase 5A Semantic Enhanced Subsumption Analysis")
        analysis.append("")
        
        # 1. Rule and context
        analysis.append("## 1. **Regel og Kontekst**")
        analysis.append(f"- **{rule['source']} {rule['paragraph']}**: {rule['text'][:200]}...")
        analysis.append(f"- **Kontekst type**: {rule.get('context_type', 'general')}")
        analysis.append("")
        
        # 2. Semantic matching results
        analysis.append("## 2. **Semantisk Matching**")
        condition_groups = {}
        for match in semantic_matches:
            if match.rule_condition not in condition_groups:
                condition_groups[match.rule_condition] = []
            condition_groups[match.rule_condition].append(match)
        
        for condition, matches in condition_groups.items():
            best_match = max(matches, key=lambda m: m.combined_score)
            analysis.append(f"### {condition}")
            analysis.append(f"**Bedste match**: {best_match.reasoning}")
            analysis.append(f"**Semantisk score**: {best_match.semantic_score:.3f}")
            analysis.append(f"**Kombineret score**: {best_match.combined_score:.3f}")
            if best_match.matched_concepts:
                analysis.append(f"**Matchede begreber**: {', '.join(best_match.matched_concepts)}")
            analysis.append("")
        
        # 3. Implicit conditions
        if implicit_conditions:
            analysis.append("## 3. **Implicitte Betingelser**")
            for ic in implicit_conditions:
                analysis.append(f"### {ic.condition_text}")
                analysis.append(f"**Juridisk basis**: {ic.legal_basis}")
                analysis.append(f"**Confidence**: {ic.confidence:.2f}")
                analysis.append("")
        
        # 4. Evidence chains
        analysis.append("## 4. **Semantiske Evidens-kæder**")
        for chain in evidence_chains[:3]:
            analysis.append(f"### {chain['chain_id']}")
            analysis.append(f"**Semantisk styrke**: {chain['combined_score']:.2f}")
            analysis.append("**Reasoning:**")
            for step in chain['reasoning_steps']:
                analysis.append(f"- {step}")
            analysis.append("")
        
        # 5. Missing facts
        if missing_facts:
            analysis.append("## 5. **Semantiske Gaps**")
            for fact in missing_facts:
                analysis.append(f"### {fact['description']}")
                analysis.append(f"**Type**: {fact.get('condition_type', 'unknown')}")
                if fact.get('suggested_synonyms'):
                    analysis.append(f"**Mulige synonymer**: {', '.join(fact['suggested_synonyms'])}")
                analysis.append("")
        
        # 6. Conclusion
        confidence = self._calculate_semantic_confidence(semantic_matches, missing_facts)
        analysis.append("## 6. **Semantisk Konklusion**")
        analysis.append(f"**Samlet semantisk confidence**: {confidence:.3f}")
        
        semantic_quality = len([m for m in semantic_matches if m.semantic_score > 0.5])
        analysis.append(f"**Høj-kvalitets semantiske matches**: {semantic_quality}")
        
        return "\n".join(analysis)
    
    def _generate_semantic_reasoning(self, semantic_matches: List[SemanticMatch],
                                   implicit_conditions: List[ImplicitCondition],
                                   missing_facts: List[Dict]) -> str:
        """Generate semantic reasoning explanation"""
        explanation = []
        
        explanation.append("🧠 **Semantisk Reasoning Process:**")
        explanation.append("")
        
        # Semantic matching overview
        total_matches = len(semantic_matches)
        semantic_count = len([m for m in semantic_matches if m.semantic_score > 0.3])
        keyword_count = len([m for m in semantic_matches if m.keyword_score > 0.5 and m.semantic_score <= 0.3])
        
        explanation.append(f"📊 **Matching Oversigt:**")
        explanation.append(f"- Total matches: {total_matches}")
        explanation.append(f"- Semantiske matches: {semantic_count}")
        explanation.append(f"- Nøgleords matches: {keyword_count}")
        explanation.append("")
        
        # Quality analysis
        high_quality = len([m for m in semantic_matches if m.combined_score > 0.7])
        if high_quality > 0:
            explanation.append(f"✅ **{high_quality} høj-kvalitets matches** (score > 0.7)")
        
        # Implicit conditions found
        if implicit_conditions:
            explanation.append(f"🔍 **{len(implicit_conditions)} implicitte betingelser** identificeret")
            for ic in implicit_conditions[:2]:
                explanation.append(f"  - {ic.condition_text} (confidence: {ic.confidence:.2f})")
        
        # Semantic gaps
        semantic_gaps = len([f for f in missing_facts if f.get('semantic_gap')])
        if semantic_gaps:
            explanation.append(f"⚠️ **{semantic_gaps} semantiske gaps** fundet")
        
        explanation.append("")
        explanation.append("🎯 **Semantisk forståelse aktiveret** - systemet bruger embeddings og synonymer for præcis matching")
        
        return "\n".join(explanation)
    
    # =========================================================================
    # UTILITY METHODS
    # =========================================================================
    
    def _get_synonyms_for_condition(self, condition: str) -> List[str]:
        """Get relevant synonyms for a condition"""
        synonyms = []
        condition_lower = condition.lower()
        
        for concept, synonym_list in self.legal_synonyms.items():
            if any(word in condition_lower for word in synonym_list):
                synonyms.extend(synonym_list[:3])  # Top 3 synonyms
        
        return list(set(synonyms))
    
    def _get_alternative_phrasings(self, condition: str) -> List[str]:
        """Get alternative phrasings for a condition"""
        alternatives = []
        
        if 'bopæl' in condition.lower():
            alternatives = [
                "fast bolig i Danmark",
                "hjemsted i DK", 
                "sædvanlig bopæl",
                "primær opholdsted"
            ]
        elif 'arbejde' in condition.lower() and 'udland' in condition.lower():
            alternatives = [
                "beskæftigelse i udlandet",
                "erhvervsaktivitet uden for Danmark",
                "udenlandsk arbejdsudførelse",
                "job i tredje land"
            ]
        
        return alternatives
    
    def _extract_used_synonyms(self, semantic_matches: List[SemanticMatch]) -> Dict[str, List[str]]:
        """Extract which synonyms were used in matching"""
        used_synonyms = {}
        
        for match in semantic_matches:
            for concept in match.matched_concepts:
                if concept not in used_synonyms:
                    used_synonyms[concept] = []
                
                # Find which specific synonyms were matched
                fact_words = set(match.fact_text.lower().split())
                condition_words = set(match.rule_condition.lower().split())
                
                if concept in self.legal_synonyms:
                    for synonym in self.legal_synonyms[concept]:
                        if synonym in fact_words or synonym in condition_words:
                            if synonym not in used_synonyms[concept]:
                                used_synonyms[concept].append(synonym)
        
        return used_synonyms

# =============================================================================
# INTEGRATION INTERFACE
# =============================================================================

class Phase5ASemanticInterface:
    """
    Interface for semantic Phase 5A system
    
    MAJOR IMPROVEMENTS:
    ✅ Semantic matching replaces naive string matching
    ✅ Legal synonym awareness
    ✅ Implicit condition detection
    ✅ Context-aware rule interpretation
    ✅ Professional semantic analysis
    """
    
    def __init__(self, openai_api_key: Optional[str] = None):
        self.system = SemanticSubsumptionSystem(openai_api_key)
        self.available = True
        self.semantic_enabled = self.system.embeddings_enabled
    
    def analyze_subsumption(self, facts: List[Dict], rule: Dict) -> SemanticSubsumptionResult:
        """Main interface method with semantic enhancement"""
        return self.system.analyze_semantic_subsumption(facts, rule)
    
    def get_semantic_matches(self, facts: List[Dict], rule: Dict) -> List[SemanticMatch]:
        """Get detailed semantic matching results"""
        result = self.system.analyze_semantic_subsumption(facts, rule)
        return result.semantic_matches
    
    def get_implicit_conditions(self, rule: Dict) -> List[ImplicitCondition]:
        """Get detected implicit conditions"""
        processed_rule = self.system._process_rule_semantic(rule)
        return self.system._detect_implicit_conditions(processed_rule)

def create_semantic_phase_5a_system(openai_api_key: Optional[str] = None) -> Phase5ASemanticInterface:
    """Create semantic-enhanced Phase 5A system"""
    return Phase5ASemanticInterface(openai_api_key)

# =============================================================================
# USAGE EXAMPLE
# =============================================================================

"""
# Usage with semantic enhancements:

# Initialize with OpenAI API key for embeddings
system = create_semantic_phase_5a_system(openai_api_key="your_key_here")

# Analyze with semantic understanding
result = system.analyze_subsumption(facts, rule)

# Access semantic results
print("Semantic conclusion:", result.explicit_conclusion)
print("Semantic confidence:", result.overall_confidence)
print("Implicit conditions found:", len(result.implicit_conditions))

# View semantic matches
for match in result.semantic_matches[:3]:
    print(f"Match: {match.fact_text[:50]}... -> {match.rule_condition}")
    print(f"Semantic score: {match.semantic_score:.3f}")
    print(f"Reasoning: {match.reasoning}")

# Benefits over basic version:
# ✅ "fast bolig i København" matches "bopæl requirement" 
# ✅ "arbejde i Tyskland" matches "arbejde udført i udlandet"
# ✅ Detects implicit § 33A requirement for foreign work
# ✅ Understands legal synonyms and variations
# ✅ More accurate subsumption results
""" 