#!/usr/bin/env python3
"""
Subquery Generator - Generate intelligent sub-queries for complex questions
LLM-based decomposition of complex juridical queries
"""

import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from ..llm import LLMManager, LLMConfig
from .complexity_detector import QueryComplexity, ComplexityAnalysis

class SubqueryType(Enum):
    """Types of sub-queries"""
    DEFINITION = "definition"          # "Hvad er X?"
    PROCEDURE = "procedure"            # "Hvordan gør man X?"
    COMPARISON = "comparison"          # "Forskel mellem X og Y?"
    CALCULATION = "calculation"        # "Hvordan beregnes X?"
    CONDITION = "condition"            # "Hvornår gælder X?"
    CONSEQUENCE = "consequence"        # "Hvad sker hvis X?"
    REFERENCE = "reference"            # "§ X stk Y"

@dataclass
class SubQuery:
    """Individual sub-query"""
    id: int
    query: str
    type: SubqueryType
    priority: str  # "high", "medium", "low"
    search_strategy: str
    dependencies: List[int]  # IDs of sub-queries this depends on
    estimated_complexity: float
    metadata: Dict

@dataclass
class DecompositionResult:
    """Result of query decomposition"""
    original_query: str
    complexity_score: float
    needs_decomposition: bool
    sub_queries: List[SubQuery]
    synthesis_strategy: str
    expected_sources: Tuple[int, int]  # (min, max)
    decomposition_confidence: float
    reasoning: str
    metadata: Dict

class SubqueryGenerator:
    """
    Generate intelligent sub-queries using LLM analysis
    """
    
    def __init__(self, llm_manager: LLMManager, verbose: bool = False):
        """
        Initialize subquery generator
        
        Args:
            llm_manager: LLM manager for query analysis
            verbose: Print debug information
        """
        self.llm_manager = llm_manager
        self.verbose = verbose
        
        # Decomposition patterns
        self.decomposition_triggers = {
            'comparison': [
                r'\b(forskel|forskellig|sammenlign|kontra|versus|vs\.?)\b',
                r'\b(i forhold til|sammenlignet med)\b'
            ],
            'multiple_concepts': [
                r'\b(og|samt|også|desuden)\b.*\b(og|samt|også|desuden)\b',  # Multiple "and"s
                r'\b(både.*og|enten.*eller)\b'
            ],
            'conditional': [
                r'\b(hvis|når|under hvilke|i tilfælde af)\b',
                r'\b(betingelser|forudsætninger|krav)\b'
            ],
            'procedural': [
                r'\b(hvordan.*og.*)\b',  # "Hvordan X og Y"
                r'\b(trin|proces|fremgangsmåde).*\b(og|samt)\b'
            ]
        }
        
        if verbose:
            print("✅ Subquery Generator initialized")
    
    def decompose_query(self, query: str, complexity: ComplexityAnalysis) -> DecompositionResult:
        """
        Decompose complex query into sub-queries
        
        Args:
            query: Original query to decompose
            complexity: Complexity analysis result
            
        Returns:
            DecompositionResult with sub-queries and strategy
        """
        if self.verbose:
            print(f"🔄 Decomposing query: '{query[:50]}...'")
        
        # Quick check if decomposition is needed
        if complexity.complexity in [QueryComplexity.SIMPLE]:
            return self._create_simple_result(query, complexity)
        
        # Detect decomposition type
        decomposition_type = self._detect_decomposition_type(query)
        
        if complexity.complexity == QueryComplexity.MEDIUM and decomposition_type == "none":
            return self._create_simple_result(query, complexity)
        
        # Generate sub-queries using LLM
        try:
            sub_queries = self._generate_subqueries_with_llm(query, decomposition_type, complexity)
            
            if not sub_queries:
                # Fallback to rule-based decomposition
                sub_queries = self._generate_subqueries_rule_based(query, decomposition_type)
            
            # Determine synthesis strategy
            synthesis_strategy = self._determine_synthesis_strategy(decomposition_type, sub_queries)
            
            # Estimate source requirements
            expected_sources = self._estimate_source_requirements(sub_queries)
            
            # Calculate confidence
            decomposition_confidence = self._calculate_decomposition_confidence(
                query, sub_queries, complexity
            )
            
            reasoning = f"Decomposed into {len(sub_queries)} sub-queries using {decomposition_type} strategy"
            
            if self.verbose:
                print(f"   ✅ Generated {len(sub_queries)} sub-queries")
                for sq in sub_queries:
                    print(f"      {sq.id}. {sq.query} ({sq.type.value}, {sq.priority})")
            
            return DecompositionResult(
                original_query=query,
                complexity_score=complexity.confidence,
                needs_decomposition=True,
                sub_queries=sub_queries,
                synthesis_strategy=synthesis_strategy,
                expected_sources=expected_sources,
                decomposition_confidence=decomposition_confidence,
                reasoning=reasoning,
                metadata={
                    "decomposition_type": decomposition_type,
                    "llm_used": True,
                    "subquery_count": len(sub_queries)
                }
            )
            
        except Exception as e:
            if self.verbose:
                print(f"   ❌ LLM decomposition failed: {e}")
            
            # Fallback to simple strategy
            return self._create_simple_result(query, complexity)
    
    def _create_simple_result(self, query: str, complexity: ComplexityAnalysis) -> DecompositionResult:
        """Create result for simple queries that don't need decomposition"""
        return DecompositionResult(
            original_query=query,
            complexity_score=complexity.confidence,
            needs_decomposition=False,
            sub_queries=[],
            synthesis_strategy="direct",
            expected_sources=(2, 5),
            decomposition_confidence=1.0,
            reasoning="Query is simple enough for direct processing",
            metadata={"decomposition_type": "none", "llm_used": False, "subquery_count": 0}
        )
    
    def _detect_decomposition_type(self, query: str) -> str:
        """Detect what type of decomposition is needed"""
        query_lower = query.lower()
        
        # Check for comparison indicators
        for pattern in self.decomposition_triggers['comparison']:
            if re.search(pattern, query_lower):
                return "comparison"
        
        # Check for multiple concepts
        for pattern in self.decomposition_triggers['multiple_concepts']:
            if re.search(pattern, query_lower):
                return "multiple_concepts"
        
        # Check for conditional queries
        for pattern in self.decomposition_triggers['conditional']:
            if re.search(pattern, query_lower):
                return "conditional"
        
        # Check for procedural queries
        for pattern in self.decomposition_triggers['procedural']:
            if re.search(pattern, query_lower):
                return "procedural"
        
        return "general"
    
    def _generate_subqueries_with_llm(self, query: str, decomposition_type: str, complexity: ComplexityAnalysis) -> List[SubQuery]:
        """Generate sub-queries using LLM analysis"""
        
        prompt = self._build_decomposition_prompt(query, decomposition_type)
        
        try:
            # Use the fastest model for decomposition
            response = self.llm_manager.generate(
                prompt=prompt,
                system_prompt="Du er en juridisk ekspert der skal opdele komplekse spørgsmål i simple sub-spørgsmål."
            )
            
            if not response or not response.content:
                return []
            
            # Parse LLM response into sub-queries
            sub_queries = self._parse_llm_response(response.content, decomposition_type)
            
            return sub_queries
            
        except Exception as e:
            if self.verbose:
                print(f"   ⚠️ LLM generation failed: {e}")
            return []
    
    def _build_decomposition_prompt(self, query: str, decomposition_type: str) -> str:
        """Build prompt for LLM-based query decomposition"""
        
        base_prompt = f"""Du er en juridisk ekspert der skal opdele komplekse spørgsmål i simple sub-spørgsmål.

ORIGINAL SPØRGSMÅL: "{query}"

DECOMPOSITION TYPE: {decomposition_type}

Opdel spørgsmålet i 2-4 simple sub-spørgsmål der hver især kan besvares direkte.

RETNINGSLINJER:
1. Hvert sub-spørgsmål skal være selvstændigt besvarligt
2. Sub-spørgsmål skal være logisk ordnet (fra grundlæggende til specifikt)
3. Brug dansk juridisk terminologi
4. Fokuser på skattelovgivning og juridiske regler

OUTPUT FORMAT:
1. [DEFINITION/PROCEDURE/COMPARISON/CONDITION] Hvad er...?
2. [TYPE] Hvordan...?
3. [TYPE] Hvilke...?

Kun output sub-spørgsmålene, intet andet."""
        
        if decomposition_type == "comparison":
            base_prompt += "\n\nEKSEMPEL for sammenligning:\nOriginal: 'Forskel mellem aktieindkomst og kapitalindkomst?'\n1. [DEFINITION] Hvad er aktieindkomst?\n2. [DEFINITION] Hvad er kapitalindkomst?\n3. [COMPARISON] Hvordan adskiller beskatningen sig mellem aktieindkomst og kapitalindkomst?"
        
        return base_prompt
    
    def _parse_llm_response(self, response: str, decomposition_type: str) -> List[SubQuery]:
        """Parse LLM response into SubQuery objects"""
        sub_queries = []
        
        # Extract numbered lines
        lines = [line.strip() for line in response.split('\n') if line.strip()]
        
        for i, line in enumerate(lines):
            # Skip non-numbered lines
            if not re.match(r'^\d+\.', line):
                continue
            
            # Extract type and query
            type_match = re.search(r'\[([A-Z]+)\]', line)
            query_text = re.sub(r'^\d+\.\s*(\[.*?\])?\s*', '', line)
            
            if not query_text:
                continue
            
            # Determine sub-query type
            subquery_type = SubqueryType.DEFINITION  # Default
            if type_match:
                type_str = type_match.group(1).lower()
                if type_str in [t.value for t in SubqueryType]:
                    subquery_type = SubqueryType(type_str)
            
            # Determine priority based on position and type
            if i == 0 or subquery_type in [SubqueryType.DEFINITION]:
                priority = "high"
            elif subquery_type in [SubqueryType.COMPARISON, SubqueryType.PROCEDURE]:
                priority = "high"
            else:
                priority = "medium"
            
            # Determine search strategy
            search_strategy = self._determine_search_strategy(subquery_type, query_text)
            
            sub_query = SubQuery(
                id=i + 1,
                query=query_text,
                type=subquery_type,
                priority=priority,
                search_strategy=search_strategy,
                dependencies=[],  # Dependencies will be set later
                estimated_complexity=0.5 + i * 0.1,  # Increasing complexity
                metadata={
                    "generated_by": "llm",
                    "decomposition_type": decomposition_type
                }
            )
            
            sub_queries.append(sub_query)
        
        return sub_queries
    
    def _generate_subqueries_rule_based(self, query: str, decomposition_type: str) -> List[SubQuery]:
        """Fallback rule-based sub-query generation"""
        sub_queries = []
        
        if decomposition_type == "comparison":
            # Extract entities being compared
            entities = self._extract_comparison_entities(query)
            if len(entities) >= 2:
                for i, entity in enumerate(entities[:2]):
                    sub_query = SubQuery(
                        id=i + 1,
                        query=f"Hvad er {entity}?",
                        type=SubqueryType.DEFINITION,
                        priority="high",
                        search_strategy="semantic_with_paragraph_backup",
                        dependencies=[],
                        estimated_complexity=0.5,
                        metadata={"generated_by": "rule_based", "entity": entity}
                    )
                    sub_queries.append(sub_query)
                
                # Add comparison query
                comparison_query = SubQuery(
                    id=len(entities) + 1,
                    query=f"Hvad er forskellen mellem {entities[0]} og {entities[1]}?",
                    type=SubqueryType.COMPARISON,
                    priority="high",
                    search_strategy="semantic",
                    dependencies=[1, 2],
                    estimated_complexity=0.8,
                    metadata={"generated_by": "rule_based"}
                )
                sub_queries.append(comparison_query)
        
        return sub_queries
    
    def _extract_comparison_entities(self, query: str) -> List[str]:
        """Extract entities being compared in a comparison query"""
        # Simple pattern matching for now
        patterns = [
            r'mellem\s+([^og]+)\s+og\s+([^?]+)',
            r'([^vs]+)\s+vs\.?\s+([^?]+)',
            r'([^kontra]+)\s+kontra\s+([^?]+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, query.lower())
            if match:
                entity1 = match.group(1).strip()
                entity2 = match.group(2).strip()
                return [entity1, entity2]
        
        return []
    
    def _determine_search_strategy(self, subquery_type: SubqueryType, query_text: str) -> str:
        """Determine optimal search strategy for a sub-query"""
        
        # Check for paragraph references
        if re.search(r'§\s*\d+', query_text):
            return "paragraph_first"
        
        # Strategy based on sub-query type
        if subquery_type == SubqueryType.DEFINITION:
            return "semantic_with_paragraph_backup"
        elif subquery_type == SubqueryType.PROCEDURE:
            return "semantic"
        elif subquery_type == SubqueryType.COMPARISON:
            return "semantic"
        elif subquery_type == SubqueryType.REFERENCE:
            return "paragraph_first"
        else:
            return "auto"
    
    def _determine_synthesis_strategy(self, decomposition_type: str, sub_queries: List[SubQuery]) -> str:
        """Determine how to synthesize results from sub-queries"""
        
        if decomposition_type == "comparison":
            return "comparative_analysis"
        elif decomposition_type == "procedural":
            return "sequential_synthesis"
        elif decomposition_type == "conditional":
            return "conditional_synthesis"
        else:
            return "integrated_synthesis"
    
    def _estimate_source_requirements(self, sub_queries: List[SubQuery]) -> Tuple[int, int]:
        """Estimate how many sources will be needed"""
        
        if not sub_queries:
            return (2, 5)
        
        # Base requirement per sub-query
        base_per_query = 2
        total_min = len(sub_queries) * base_per_query
        total_max = len(sub_queries) * (base_per_query + 2)
        
        # Adjust based on complexity
        high_priority_count = sum(1 for sq in sub_queries if sq.priority == "high")
        total_max += high_priority_count * 2
        
        return (max(3, total_min), min(15, total_max))
    
    def _calculate_decomposition_confidence(self, query: str, sub_queries: List[SubQuery], complexity: ComplexityAnalysis) -> float:
        """Calculate confidence in the decomposition quality"""
        
        if not sub_queries:
            return 0.5
        
        # Base confidence from complexity analysis
        base_confidence = complexity.confidence
        
        # Adjust based on sub-query quality
        if len(sub_queries) < 2:
            return max(0.3, base_confidence - 0.2)
        elif len(sub_queries) > 5:
            return max(0.4, base_confidence - 0.1)
        
        # Check if sub-queries cover the original query well
        coverage_score = self._assess_coverage(query, sub_queries)
        
        final_confidence = (base_confidence + coverage_score) / 2
        
        return min(0.95, max(0.4, final_confidence))
    
    def _assess_coverage(self, original_query: str, sub_queries: List[SubQuery]) -> float:
        """Assess how well sub-queries cover the original query"""
        
        # Simple keyword-based coverage assessment
        original_words = set(original_query.lower().split())
        subquery_words = set()
        
        for sq in sub_queries:
            subquery_words.update(sq.query.lower().split())
        
        # Remove common words
        common_words = {'hvad', 'er', 'hvordan', 'hvor', 'og', 'eller', 'der', 'det', 'en', 'et'}
        original_words -= common_words
        subquery_words -= common_words
        
        if not original_words:
            return 0.7
        
        coverage = len(original_words & subquery_words) / len(original_words)
        return coverage 