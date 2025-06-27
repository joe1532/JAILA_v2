#!/usr/bin/env python3
"""
Query Analyzer - Main coordinator for query analysis operations
Extracted from MultihopJuridiskRAG._analyze_query method
"""

import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from .complexity_detector import ComplexityDetector, QueryComplexity, ComplexityAnalysis

class AnalysisType(Enum):
    """Types of query analysis"""
    BASIC = "basic"
    DETAILED = "detailed"
    LLM_ENHANCED = "llm_enhanced"

@dataclass
class AnalysisConfig:
    """Configuration for query analysis"""
    analysis_type: AnalysisType = AnalysisType.DETAILED
    enable_llm_analysis: bool = False
    detect_legal_entities: bool = True
    detect_references: bool = True
    detect_intent: bool = True

@dataclass
class QueryAnalysis:
    """Complete query analysis result"""
    # Basic analysis
    query: str
    complexity: ComplexityAnalysis
    
    # Legal analysis
    paragraph_references: List[str]
    stykke_references: List[str]
    nummer_references: List[str]
    law_filter: Optional[str]
    legal_entities: List[str]
    
    # Intent analysis
    query_intent: str
    question_type: str
    requires_definition: bool
    requires_procedure: bool
    requires_calculation: bool
    
    # Strategy recommendations
    recommended_search_strategy: str
    recommended_retrieval_limit: int
    requires_multihop: bool
    
    # Metadata
    confidence: float
    analysis_time: float
    metadata: Dict

class QueryAnalyzer:
    """
    Main query analyzer that coordinates all analysis operations
    Extracted from MultihopJuridiskRAG for modular architecture
    """
    
    def __init__(self, config: AnalysisConfig = None, verbose: bool = False):
        """
        Initialize query analyzer
        
        Args:
            config: Analysis configuration
            verbose: Print debug information
        """
        self.config = config or AnalysisConfig()
        self.verbose = verbose
        
        # Initialize complexity detector
        self.complexity_detector = ComplexityDetector(verbose)
        
        # Legal entity patterns
        self.legal_entities = {
            'love': [
                'kildeskatteloven', 'ligningsloven', 'selskabsskatteloven',
                'momsloven', 'skatteforvaltningsloven', 'skattekontrolloven'
            ],
            'begreber': [
                'skattepligt', 'fradrag', 'indkomst', 'maskeret udbytte',
                'goodwill', 'afskrivning', 'rente', 'udbytte'
            ],
            'enheder': [
                'selskab', 'person', 'virksomhed', 'koncern',
                'datterselskab', 'moderselskab'
            ]
        }
        
        # Intent patterns
        self.intent_patterns = {
            'definition': [
                r'\b(hvad er|definition|betyder|indebærer|forstås ved)\b',
                r'\b(defineret som|defineres som)\b'
            ],
            'procedure': [
                r'\b(hvordan|fremgangsmåde|proces|skal)\b',
                r'\b(beregnes|opgøres|fastsættes)\b'
            ],
            'calculation': [
                r'\b(beregn|udregn|opgør|fastsæt)\b',
                r'\b(procent|sats|værdi|beløb)\b'
            ],
            'comparison': [
                r'\b(forskel|sammenlign|kontra|versus)\b',
                r'\b(i forhold til|sammenlignet med)\b'
            ],
            'consequence': [
                r'\b(konsekvens|følge|resultat|virkning)\b',
                r'\b(hvis|når|under hvilke)\b'
            ]
        }
        
        if verbose:
            print("✅ Query Analyzer initialized")
            print(f"   Analysis type: {self.config.analysis_type.value}")
    
    def analyze_query(self, query: str) -> QueryAnalysis:
        """
        Perform complete query analysis
        
        Args:
            query: Query to analyze
            
        Returns:
            Complete QueryAnalysis result
        """
        import time
        start_time = time.time()
        
        if self.verbose:
            print(f"🔍 Analyzing query: '{query[:50]}...'")
        
        # 1. Complexity analysis
        complexity = self.complexity_detector.analyze_complexity(query)
        
        # 2. Legal reference detection
        paragraph_refs = self._detect_paragraph_references(query)
        stykke_refs = self._detect_stykke_references(query)
        nummer_refs = self._detect_nummer_references(query)
        law_filter = self._detect_law_filter(query)
        
        # 3. Legal entity detection
        legal_entities = self._detect_legal_entities(query) if self.config.detect_legal_entities else []
        
        # 4. Intent analysis
        intent_analysis = self._analyze_intent(query) if self.config.detect_intent else {
            'query_intent': 'unknown',
            'question_type': 'general',
            'requires_definition': False,
            'requires_procedure': False,
            'requires_calculation': False
        }
        
        # 5. Strategy recommendations
        strategy_recommendations = self._recommend_strategy(
            complexity, paragraph_refs, stykke_refs, nummer_refs, law_filter, intent_analysis
        )
        
        analysis_time = time.time() - start_time
        
        # Calculate overall confidence
        confidence = self._calculate_confidence(
            complexity, paragraph_refs, law_filter, intent_analysis
        )
        
        analysis = QueryAnalysis(
            query=query,
            complexity=complexity,
            paragraph_references=paragraph_refs,
            stykke_references=stykke_refs,
            nummer_references=nummer_refs,
            law_filter=law_filter,
            legal_entities=legal_entities,
            query_intent=intent_analysis['query_intent'],
            question_type=intent_analysis['question_type'],
            requires_definition=intent_analysis['requires_definition'],
            requires_procedure=intent_analysis['requires_procedure'],
            requires_calculation=intent_analysis['requires_calculation'],
            recommended_search_strategy=strategy_recommendations['search_strategy'],
            recommended_retrieval_limit=strategy_recommendations['retrieval_limit'],
            requires_multihop=strategy_recommendations['requires_multihop'],
            confidence=confidence,
            analysis_time=analysis_time,
            metadata={
                'analysis_type': self.config.analysis_type.value,
                'timestamp': time.time(),
                'word_count': len(query.split()),
                'character_count': len(query)
            }
        )
        
        if self.verbose:
            print(f"✅ Analysis complete in {analysis_time:.3f}s")
            print(f"   Complexity: {complexity.complexity.value}")
            print(f"   Strategy: {strategy_recommendations['search_strategy']}")
            print(f"   Confidence: {confidence:.2f}")
        
        return analysis
    
    def analyze(self, query: str) -> QueryAnalysis:
        """
        Backwards compatibility alias for analyze_query
        """
        return self.analyze_query(query)
    
    def _detect_paragraph_references(self, query: str) -> List[str]:
        """Detect paragraph references in query"""
        patterns = [
            r'§\s*(\d+\s*[a-zA-Z]*)',
            r'paragraf\s*(\d+\s*[a-zA-Z]*)',
            r'section\s*(\d+\s*[a-zA-Z]*)',
        ]
        
        references = []
        for pattern in patterns:
            matches = re.findall(pattern, query.lower())
            normalized_matches = [match.strip().upper() for match in matches]
            references.extend(normalized_matches)
        
        return list(set(references))
    
    def _detect_stykke_references(self, query: str) -> List[str]:
        """Detect stykke references in query"""
        patterns = [
            r'stk\.?\s*(\d+)',
            r'stykke\s*(\d+)',
        ]
        
        stykke_refs = []
        for pattern in patterns:
            matches = re.findall(pattern, query.lower())
            stykke_refs.extend(matches)
        
        return list(set(stykke_refs))
    
    def _detect_nummer_references(self, query: str) -> List[str]:
        """Detect nummer references in query"""
        patterns = [
            r'nr\.?\s*(\d+)',
            r'nummer\s*(\d+)',
        ]
        
        nummer_refs = []
        for pattern in patterns:
            matches = re.findall(pattern, query.lower())
            nummer_refs.extend(matches)
        
        return list(set(nummer_refs))
    
    def _detect_law_filter(self, query: str) -> Optional[str]:
        """Detect which law is referenced in query"""
        query_lower = query.lower()
        
        law_filters = {
            'kildeskat': 'Kildeskatteloven',
            'lignings': 'Ligningsloven',
            'selskabsskat': 'Selskabsskatteloven',
            'moms': 'Momsloven',
            'skatteforvaltning': 'Skatteforvaltningsloven',
            'skattekontrol': 'Skattekontrolloven'
        }
        
        for key, law_name in law_filters.items():
            if key in query_lower:
                return law_name
        
        return None
    
    def _detect_legal_entities(self, query: str) -> List[str]:
        """Detect legal entities mentioned in query"""
        query_lower = query.lower()
        entities = []
        
        for category, terms in self.legal_entities.items():
            for term in terms:
                if term.lower() in query_lower:
                    entities.append(term)
        
        return list(set(entities))
    
    def _analyze_intent(self, query: str) -> Dict:
        """Analyze query intent and question type"""
        query_lower = query.lower()
        
        # Detect intent types
        detected_intents = []
        for intent, patterns in self.intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    detected_intents.append(intent)
                    break
        
        # Determine primary intent
        if 'definition' in detected_intents:
            primary_intent = 'definition'
            question_type = 'what'
        elif 'procedure' in detected_intents:
            primary_intent = 'procedure'
            question_type = 'how'
        elif 'calculation' in detected_intents:
            primary_intent = 'calculation'
            question_type = 'calculate'
        elif 'comparison' in detected_intents:
            primary_intent = 'comparison'
            question_type = 'compare'
        elif 'consequence' in detected_intents:
            primary_intent = 'consequence'
            question_type = 'conditional'
        else:
            primary_intent = 'general'
            question_type = 'general'
        
        return {
            'query_intent': primary_intent,
            'question_type': question_type,
            'requires_definition': 'definition' in detected_intents,
            'requires_procedure': 'procedure' in detected_intents,
            'requires_calculation': 'calculation' in detected_intents,
            'detected_intents': detected_intents
        }
    
    def _recommend_strategy(self, complexity: ComplexityAnalysis, paragraph_refs: List[str],
                          stykke_refs: List[str], nummer_refs: List[str], 
                          law_filter: Optional[str], intent_analysis: Dict) -> Dict:
        """Recommend search strategy based on analysis"""
        
        # Base recommendations on complexity
        if complexity.complexity == QueryComplexity.SIMPLE and paragraph_refs:
            search_strategy = "paragraph"
            retrieval_limit = 3
            requires_multihop = False
            
        elif complexity.complexity == QueryComplexity.COMPLEX:
            search_strategy = "auto"
            retrieval_limit = 8
            requires_multihop = True
            
        else:  # Medium complexity
            if law_filter or intent_analysis['requires_definition']:
                search_strategy = "semantic"
                retrieval_limit = 5
            else:
                search_strategy = "auto"
                retrieval_limit = 5
            requires_multihop = False
        
        # Adjust based on intent
        if intent_analysis['requires_calculation']:
            retrieval_limit = min(retrieval_limit, 3)  # Focused search for calculations
        elif intent_analysis['query_intent'] == 'comparison':
            retrieval_limit = max(retrieval_limit, 6)  # More docs for comparison
            requires_multihop = True
        
        return {
            'search_strategy': search_strategy,
            'retrieval_limit': retrieval_limit,
            'requires_multihop': requires_multihop
        }
    
    def _calculate_confidence(self, complexity: ComplexityAnalysis, paragraph_refs: List[str],
                            law_filter: Optional[str], intent_analysis: Dict) -> float:
        """Calculate overall analysis confidence"""
        confidence_factors = []
        
        # Complexity confidence
        confidence_factors.append(complexity.confidence)
        
        # Reference detection confidence
        if paragraph_refs:
            confidence_factors.append(0.9)  # High confidence with specific refs
        elif law_filter:
            confidence_factors.append(0.7)  # Medium confidence with law context
        else:
            confidence_factors.append(0.5)  # Lower confidence without context
        
        # Intent detection confidence
        if intent_analysis['query_intent'] != 'general':
            confidence_factors.append(0.8)
        else:
            confidence_factors.append(0.6)
        
        # Calculate weighted average
        return sum(confidence_factors) / len(confidence_factors) 