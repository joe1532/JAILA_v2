#!/usr/bin/env python3
"""
Complexity Detector - Analyze query complexity for optimal processing
Extracted from MultihopJuridiskRAG._analyze_query
"""

import re
from enum import Enum
from typing import Dict, List, Optional
from dataclasses import dataclass

class QueryComplexity(Enum):
    """Query complexity levels"""
    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"

@dataclass
class ComplexityAnalysis:
    """Result of complexity analysis"""
    complexity: QueryComplexity
    confidence: float
    factors: Dict[str, any]
    reasoning: str
    recommended_approach: str

class ComplexityDetector:
    """
    Detect query complexity based on linguistic and legal patterns
    """
    
    def __init__(self, verbose: bool = False):
        """
        Initialize complexity detector
        
        Args:
            verbose: Print debug information
        """
        self.verbose = verbose
        
        # Complexity indicators
        self.simple_indicators = [
            r'§\s*\d+',  # Direct paragraph reference
            r'paragraf\s*\d+',  # Paragraph mention
            r'stk\.?\s*\d+',  # Stykke reference
            r'nr\.?\s*\d+',  # Number reference
        ]
        
        self.medium_indicators = [
            r'\b(sammenlign|forskel.*mellem|kontra|versus)\b',  # Comparison requests only
            r'\b(både.*og|flere.*og|forskellige.*og)\b',  # Multiple complex concepts
            r'\b(definition.*og|betyder.*og)\b',  # Complex definition requests
            r'\b(regler.*og.*bestemmelser)\b',  # Multiple rule requests
        ]
        
        self.complex_indicators = [
            r'\b(sammenhæng.*mellem|relation.*mellem)\b',  # Relationship queries (more specific)
            r'\b(konsekvenser.*af|følger.*af|resulterer.*i)\b',  # Consequence queries (more specific)  
            r'\b(både.*og.*samtidig|enten.*eller.*og)\b',  # Complex logic (more specific)
            r'\b(hvorfor.*påvirker|årsag.*til.*sammenhæng)\b',  # Causal queries (more specific)
            r'\b(påvirker.*både|påvirket.*af.*flere)\b',  # Multiple influences
        ]
        
        # Legal domain indicators
        self.legal_terms = [
            'skattepligt', 'fradrag', 'indkomst', 'skat', 'afgift',
            'selskab', 'person', 'virksomhed', 'erhverv',
            'lov', 'bekendtgørelse', 'cirkulære', 'vejledning'
        ]
        
        if verbose:
            print("✅ Complexity Detector initialized")
    
    def analyze_complexity(self, query: str) -> ComplexityAnalysis:
        """
        Analyze query complexity
        
        Args:
            query: Query to analyze
            
        Returns:
            ComplexityAnalysis with detailed results
        """
        query_lower = query.lower()
        
        # Count indicators
        simple_count = self._count_patterns(query_lower, self.simple_indicators)
        medium_count = self._count_patterns(query_lower, self.medium_indicators)
        complex_count = self._count_patterns(query_lower, self.complex_indicators)
        legal_count = self._count_terms(query_lower, self.legal_terms)
        
        # Additional factors
        word_count = len(query.split())
        sentence_count = len([s for s in query.split('.') if s.strip()])
        question_marks = query.count('?')
        
        # Enhanced detection for definition/explanation requests
        definition_patterns = [
            r'\b(hvad betyder|hvad er|definition|forklaring|indebærer)\b',
            r'\b(hvordan virker|hvordan fungerer)\b',
            r'\b(hvornår gælder|hvornår anvendes)\b'
        ]
        definition_count = self._count_patterns(query_lower, definition_patterns)
        
        # Enhanced detection for comparison queries (more specific)
        comparison_patterns = [
            r'\b(forskel.*mellem|forskellen.*mellem)\b',  # Explicit difference between
            r'\b(sammenlign.*og|sammenlignet.*med)\b',    # Explicit comparison
            r'\b(kontra|versus)\b',                       # Explicit versus
            r'\b(adskiller.*sig.*fra)\b'                 # Explicit differentiation
        ]
        comparison_count = self._count_patterns(query_lower, comparison_patterns)
        
        # Calculate complexity scores with enhanced logic
        simple_score = simple_count * 1.5  # Reduced weight for paragraph references
        medium_score = (medium_count * 1.5 + 
                       legal_count * 0.5 + 
                       definition_count * 2.0 +  # Higher weight for definitions
                       (word_count / 8))  # Word count factor
        complex_score = (complex_count * 2.0 + 
                        comparison_count * 2.5 +  # High weight for comparisons
                        (word_count / 10) + 
                        (sentence_count - 1))
        
        # FIXED: Much more restrictive determination logic
        if complex_score > 4 or comparison_count > 1:  # Raised threshold
            complexity = QueryComplexity.COMPLEX
            confidence = min(0.9, 0.5 + complex_score * 0.1)
            reasoning = f"Complex patterns detected (score: {complex_score:.1f})"
            recommended_approach = "multihop_reasoning"
            
        elif (medium_score > 4 or  # Raised threshold significantly 
              comparison_count > 0 or  # Only comparisons trigger medium
              (word_count > 15 and medium_count > 2)):  # Very long + multiple medium indicators
            complexity = QueryComplexity.MEDIUM
            confidence = 0.7
            reasoning = f"Medium complexity (comparison: {comparison_count}, medium: {medium_score:.1f})"
            recommended_approach = "standard_rag"  # Standard RAG for medium
            
        else:
            # DEFAULT: Most queries are SIMPLE now
            complexity = QueryComplexity.SIMPLE
            confidence = min(0.9, 0.6 + simple_score * 0.1)
            reasoning = f"Simple query - direct processing (simple: {simple_count}, words: {word_count})"
            recommended_approach = "direct_rag"
        
        factors = {
            "simple_indicators": simple_count,
            "medium_indicators": medium_count,
            "complex_indicators": complex_count,
            "definition_indicators": definition_count,
            "comparison_indicators": comparison_count,
            "legal_terms": legal_count,
            "word_count": word_count,
            "sentence_count": sentence_count,
            "question_marks": question_marks,
            "scores": {
                "simple": simple_score,
                "medium": medium_score,
                "complex": complex_score
            }
        }
        
        if self.verbose:
            print(f"🧠 Complexity: {complexity.value} (confidence: {confidence:.2f})")
            print(f"   Reasoning: {reasoning}")
        
        return ComplexityAnalysis(
            complexity=complexity,
            confidence=confidence,
            factors=factors,
            reasoning=reasoning,
            recommended_approach=recommended_approach
        )
    
    def _count_patterns(self, text: str, patterns: List[str]) -> int:
        """Count pattern matches in text"""
        count = 0
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            count += len(matches)
        return count
    
    def _count_terms(self, text: str, terms: List[str]) -> int:
        """Count term occurrences in text"""
        count = 0
        for term in terms:
            if term.lower() in text:
                count += 1
        return count
    
    def is_simple_query(self, query: str) -> bool:
        """Quick check if query is simple"""
        analysis = self.analyze_complexity(query)
        return analysis.complexity == QueryComplexity.SIMPLE
    
    def requires_multihop(self, query: str) -> bool:
        """Check if query requires multihop reasoning"""
        analysis = self.analyze_complexity(query)
        return analysis.complexity == QueryComplexity.COMPLEX
    
    def get_recommended_strategy(self, query: str) -> str:
        """Get recommended search strategy based on complexity"""
        analysis = self.analyze_complexity(query)
        return analysis.recommended_approach 