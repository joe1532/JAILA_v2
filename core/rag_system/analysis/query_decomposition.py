#!/usr/bin/env python3
"""
Query Decomposition Strategy - Main controller for intelligent query decomposition
Implementation of the comprehensive query decomposition strategy for JAILA RAG
"""

import asyncio
import time
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum

from .query_analyzer import QueryAnalyzer, QueryAnalysis, AnalysisConfig
from .subquery_generator import SubqueryGenerator, DecompositionResult, SubQuery
from .complexity_detector import ComplexityAnalysis, QueryComplexity
from ..llm import LLMManager

class DecompositionStrategy(Enum):
    """Available decomposition strategies"""
    DIRECT = "direct"                    # No decomposition needed
    COMPARISON = "comparison"            # A vs B decomposition
    MULTI_CONCEPT = "multi_concept"      # Multiple concepts decomposition
    CONDITIONAL = "conditional"          # If-then style decomposition
    PROCEDURAL = "procedural"           # How-to style decomposition
    GENERAL = "general"                 # General LLM-based decomposition

@dataclass
class DecompositionConfig:
    """Configuration for query decomposition"""
    max_subqueries: int = 5
    enable_llm_decomposition: bool = True
    enable_parallel_execution: bool = True
    synthesis_strategy: str = "adaptive"
    confidence_threshold: float = 0.7
    timeout_seconds: int = 30
    verbose: bool = False
    # GPT-4o specific settings
    llm_model: str = "gpt-4o-2024-08-06"
    llm_temperature: float = 0.1
    use_llm_for_medium_complexity: bool = True  # Use LLM for medium+ queries
    llm_fallback_to_regex: bool = True  # Fallback to regex if LLM fails
    context_preservation_priority: bool = True  # Prioritize context preservation

@dataclass
class ExecutionLayer:
    """A layer of subqueries that can be executed in parallel"""
    subqueries: List[SubQuery]
    layer_number: int
    dependencies_satisfied: bool = True

@dataclass
class ExecutionPlan:
    """Complete execution plan for subqueries"""
    layers: List[ExecutionLayer]
    total_subqueries: int
    estimated_time: float
    requires_parallel: bool
    metadata: Dict[str, Any]

@dataclass
class SynthesizedResult:
    """Final synthesized result from query decomposition"""
    answer: str
    sources: List[Any]
    confidence: float
    synthesis_method: str
    subquery_count: int
    decomposition_strategy: str
    execution_time: float
    metadata: Dict[str, Any]

class QueryDecompositionStrategy:
    """
    Main controller for intelligent query decomposition
    Implements the comprehensive strategy for JAILA RAG system
    """
    
    def __init__(self, 
                 llm_manager: LLMManager = None,
                 config: DecompositionConfig = None,
                 verbose: bool = False):
        """
        Initialize query decomposition strategy
        
        Args:
            llm_manager: LLM manager for advanced decomposition
            config: Configuration for decomposition
            verbose: Enable verbose logging
        """
        self.config = config or DecompositionConfig(verbose=verbose)
        self.verbose = verbose or self.config.verbose
        
        # Initialize core components
        from .query_analyzer import AnalysisType
        analysis_config = AnalysisConfig(
            enable_llm_analysis=self.config.enable_llm_decomposition,
            analysis_type=AnalysisType.DETAILED
        )
        
        self.analyzer = QueryAnalyzer(analysis_config, verbose=self.verbose)
        self.generator = SubqueryGenerator(llm_manager, verbose=self.verbose) if llm_manager else None
        self.llm_manager = llm_manager
        
        # Strategy patterns for decomposition detection
        self.strategy_patterns = {
            DecompositionStrategy.COMPARISON: [
                r'(forskel|forskellig|sammenlign|kontra|versus|vs\.?)',  # Removed \b for "forskellen"
                r'(i forhold til|sammenlignet med)'
            ],
            DecompositionStrategy.MULTI_CONCEPT: [
                r'\b(og|samt|også|desuden)\b.*\b(og|samt|også|desuden)\b',
                r'\b(både.*og|enten.*eller)\b'
            ],
            DecompositionStrategy.CONDITIONAL: [
                r'\b(hvis|når|under hvilke|i tilfælde af)\b',
                r'\b(betingelser|forudsætninger|krav)\b',
                r'\b(hvornår|under hvilke omstændigheder)\b'
            ],
            DecompositionStrategy.PROCEDURAL: [
                r'\b(hvordan|fremgangsmåde|proces|procedure)\b',
                r'\b(trin.*trin|step.*step)\b'
            ]
        }
        
        if self.verbose:
            print("✅ Query Decomposition Strategy initialized")
            print(f"   LLM Integration: {'Enabled' if llm_manager else 'Disabled'}")
            print(f"   Parallel Execution: {self.config.enable_parallel_execution}")
    
    def process_query(self, query: str, context: Dict = None) -> 'DecompositionPlan':
        """
        Main method for processing a query through decomposition strategy
        
        Args:
            query: The query to decompose
            context: Additional context for decomposition
            
        Returns:
            Complete DecompositionPlan ready for execution
        """
        start_time = time.time()
        
        if self.verbose:
            print(f"🚀 Processing query: '{query[:60]}...'")
        
        try:
            # Step 1: Analyze query characteristics
            analysis = self.analyzer.analyze_query(query)
            
            # Step 2: Determine decomposition strategy
            strategy = self._determine_strategy(analysis, context)
            
            # Step 3: Generate decomposition if needed
            decomposition = self._generate_decomposition(query, analysis, strategy)
            
            # Step 4: Create execution plan
            execution_plan = self._create_execution_plan(decomposition)
            
            processing_time = time.time() - start_time
            
            # Step 5: Create comprehensive plan
            plan = DecompositionPlan(
                query=query,
                analysis=analysis,
                strategy=strategy,
                decomposition=decomposition,
                execution_plan=execution_plan,
                processing_time=processing_time,
                config=self.config
            )
            
            if self.verbose:
                print(f"✅ Query processing complete in {processing_time:.3f}s")
                print(f"   Strategy: {strategy.value}")
                print(f"   Subqueries: {len(decomposition.sub_queries) if decomposition.sub_queries else 0}")
            
            return plan
            
        except Exception as e:
            if self.verbose:
                print(f"❌ Query processing failed: {e}")
            
            # Return simple fallback plan
            return self._create_fallback_plan(query, str(e))
    
    def _determine_strategy(self, analysis: QueryAnalysis, context: Dict = None) -> DecompositionStrategy:
        """
        Determine the optimal decomposition strategy based on query analysis
        """
        # Only use direct strategy for very simple queries
        if analysis.complexity.complexity == QueryComplexity.SIMPLE:
            # Check if it's a simple paragraph reference
            if any(ref in analysis.query for ref in ['§', 'paragraf', 'stk.', 'nr.']):
                return DecompositionStrategy.DIRECT
        
        query_lower = analysis.query.lower()
        
        # For medium and complex queries, always use LLM with pattern hint
        if analysis.complexity.complexity in [QueryComplexity.MEDIUM, QueryComplexity.COMPLEX]:
            # Detect pattern to hint to LLM, but always use LLM for decomposition
            detected_pattern = None
            for strategy, patterns in self.strategy_patterns.items():
                for pattern in patterns:
                    import re
                    if re.search(pattern, query_lower):
                        detected_pattern = strategy
                        if self.verbose:
                            print(f"   Pattern hint for LLM: {strategy.value}")
                        break
                if detected_pattern:
                    break
            
            # Always return GENERAL for LLM processing, with pattern as metadata
            return detected_pattern if detected_pattern else DecompositionStrategy.GENERAL
        
        return DecompositionStrategy.DIRECT
    
    def _generate_decomposition(self, 
                              query: str, 
                              analysis: QueryAnalysis, 
                              strategy: DecompositionStrategy) -> DecompositionResult:
        """
        Generate decomposition based on the determined strategy
        """
        if strategy == DecompositionStrategy.DIRECT:
            return DecompositionResult(
                original_query=query,
                complexity_score=analysis.complexity.confidence,
                needs_decomposition=False,
                sub_queries=[],
                synthesis_strategy="direct",
                expected_sources=(2, 5),
                decomposition_confidence=1.0,
                reasoning="Query is simple enough for direct processing",
                metadata={"strategy": strategy.value}
            )
        
        # Use GPT-4o for intelligent decomposition if available
        if self.generator and self.config.enable_llm_decomposition:
            # Try advanced GPT-4o decomposition first
            try:
                return self._decompose_with_gpt4o(query, analysis, strategy)
            except Exception as e:
                if self.verbose:
                    print(f"   ⚠️ GPT-4o decomposition failed, using SubqueryGenerator: {e}")
                return self.generator.decompose_query(query, analysis.complexity)
        elif self.generator:
            return self.generator.decompose_query(query, analysis.complexity)
        
        # Fallback to rule-based decomposition
        return self._rule_based_decomposition(query, strategy, analysis)
    
    def _rule_based_decomposition(self, 
                                query: str, 
                                strategy: DecompositionStrategy,
                                analysis: QueryAnalysis) -> DecompositionResult:
        """
        Rule-based decomposition as fallback when LLM is unavailable
        """
        sub_queries = []
        
        if strategy == DecompositionStrategy.COMPARISON:
            sub_queries = self._decompose_comparison(query)
        elif strategy == DecompositionStrategy.MULTI_CONCEPT:
            sub_queries = self._decompose_multi_concept(query)
        elif strategy == DecompositionStrategy.CONDITIONAL:
            sub_queries = self._decompose_conditional(query)
        elif strategy == DecompositionStrategy.PROCEDURAL:
            sub_queries = self._decompose_procedural(query)
        else:
            # General decomposition - create basic sub-queries
            sub_queries = self._decompose_general(query, analysis)
        
        return DecompositionResult(
            original_query=query,
            complexity_score=analysis.complexity.confidence,
            needs_decomposition=len(sub_queries) > 0,
            sub_queries=sub_queries,
            synthesis_strategy="rule_based",
            expected_sources=(len(sub_queries) * 2, len(sub_queries) * 4),
            decomposition_confidence=0.7,  # Lower confidence for rule-based
            reasoning=f"Rule-based {strategy.value} decomposition",
            metadata={"strategy": strategy.value, "method": "rule_based"}
        )
    
    def _decompose_comparison(self, query: str) -> List[SubQuery]:
        """Decompose comparison queries for Danish legal context"""
        import re
        from .subquery_generator import SubQuery, SubqueryType
        
        # For legal paragraph comparisons, use a specialized approach
        paragraph_comparison = re.search(
            r'hvad\s+er\s+forskel(?:len)?\s+på\s+(.+?)\s+og\s+(.+?)(?:\?|$)', 
            query.lower()
        )
        
        entities = []
        
        if paragraph_comparison:
            # Extract the entities more carefully for legal references
            first_entity = paragraph_comparison.group(1).strip()
            # For the second entity, we need to capture everything after "og"
            rest_of_query = query.lower()[paragraph_comparison.end(1):].strip()
            if rest_of_query.startswith('og '):
                second_entity = rest_of_query[3:].rstrip('?').strip()
                entities = [first_entity, second_entity]
        
        # Fallback patterns if the first didn't work
        if not entities:
            other_patterns = [
                # "forskel mellem A og B"
                r'forskel(?:len)?\s+mellem\s+(.+?)\s+og\s+(.+?)(?:\?|$)',
                # "A vs B"
                r'(.+?)\s+(?:vs\.?|kontra|versus)\s+(.+?)(?:\?|$)',
                # "sammenlign A og B"
                r'sammenlign\s+(.+?)\s+og\s+(.+?)(?:\?|$)'
            ]
            
            for pattern in other_patterns:
                match = re.search(pattern, query.lower())
                if match:
                    entities = [match.group(1).strip(), match.group(2).strip()]
                    break
        
        # Final fallback: manual split on "og" 
        if not entities and ' og ' in query.lower():
            # Find the main content after question words
            content = query.lower()
            for prefix in ['hvad er forskellen på ', 'forskel mellem ', 'sammenlign ']:
                if content.startswith(prefix):
                    content = content[len(prefix):]
                    break
            
            content = content.rstrip('?').strip()
            if ' og ' in content:
                parts = content.split(' og ')
                if len(parts) >= 2:
                    entities = [parts[0].strip(), ' og '.join(parts[1:]).strip()]
        
        if not entities:
            return []
        
        # Create intelligent subqueries for legal comparison
        sub_queries = []
        
        # For legal paragraph references, use precise_paragraph search
        for i, entity in enumerate(entities):
            # Detect if this is a legal paragraph reference
            if any(indicator in entity for indicator in ['§', 'paragraf', 'stk.', 'nr.', 'loven']):
                search_strategy = "precise_paragraph"
                query_text = entity  # Use the exact reference
            else:
                search_strategy = "semantic"
                query_text = f"Hvad er {entity}?"
            
            sub_queries.append(SubQuery(
                id=i + 1,
                query=query_text,
                type=SubqueryType.DEFINITION,
                priority="high",
                search_strategy=search_strategy,
                dependencies=[],
                estimated_complexity=0.4,
                metadata={
                    "entity": entity,
                    "is_legal_reference": any(indicator in entity for indicator in ['§', 'paragraf', 'stk.', 'nr.', 'loven'])
                }
            ))
        
        # Add comparison synthesis subquery
        sub_queries.append(SubQuery(
            id=len(sub_queries) + 1,
            query=f"Sammenligning og forskelle mellem {entities[0]} og {entities[1]}",
            type=SubqueryType.COMPARISON,
            priority="high", 
            search_strategy="semantic",
            dependencies=[sq.id for sq in sub_queries],
            estimated_complexity=0.7,
            metadata={
                "comparison_entities": entities,
                "original_query": query
            }
        ))
        
        return sub_queries
    
    def _decompose_multi_concept(self, query: str) -> List[SubQuery]:
        """Decompose multi-concept queries"""
        import re
        from .subquery_generator import SubQuery, SubqueryType
        
        # Extract concepts connected by "og", "samt", etc.
        concepts = re.split(r'\s+og\s+|\s+samt\s+', query.lower())
        
        if len(concepts) < 2:
            return []
        
        sub_queries = []
        for i, concept in enumerate(concepts):
            concept = concept.strip()
            if concept:
                sub_queries.append(SubQuery(
                    id=i + 1,
                    query=concept,
                    type=SubqueryType.DEFINITION,
                    priority="high",
                    search_strategy="semantic",
                    dependencies=[],
                    estimated_complexity=0.4,
                    metadata={"concept": concept}
                ))
        
        return sub_queries
    
    def _decompose_conditional(self, query: str) -> List[SubQuery]:
        """Decompose conditional queries"""
        from .subquery_generator import SubQuery, SubqueryType
        
        # Extract the main concept from conditional query
        import re
        
        # Look for patterns like "Hvornår...", "Under hvilke betingelser..."
        concept_match = re.search(r'hvornår.*?(\w+(?:\s+\w+)*)', query.lower())
        if concept_match:
            concept = concept_match.group(1)
        else:
            # Fallback to using the whole query
            concept = query.lower().replace('hvornår', '').replace('?', '').strip()
        
        sub_queries = [
            SubQuery(
                id=1,
                query=f"Betingelser for {concept}",
                type=SubqueryType.CONDITION,
                priority="high",
                search_strategy="semantic",
                dependencies=[],
                estimated_complexity=0.5,
                metadata={"concept": concept}
            ),
            SubQuery(
                id=2,
                query=f"Dokumentation krav for {concept}",
                type=SubqueryType.PROCEDURE,
                priority="medium",
                search_strategy="semantic",
                dependencies=[],
                estimated_complexity=0.4,
                metadata={"concept": concept}
            )
        ]
        
        return sub_queries
    
    def _decompose_procedural(self, query: str) -> List[SubQuery]:
        """Decompose procedural queries"""
        from .subquery_generator import SubQuery, SubqueryType
        
        # Extract the procedure target
        import re
        
        procedure_match = re.search(r'hvordan.*?(\w+(?:\s+\w+)*)', query.lower())
        if procedure_match:
            procedure = procedure_match.group(1)
        else:
            procedure = query.lower().replace('hvordan', '').replace('?', '').strip()
        
        sub_queries = [
            SubQuery(
                id=1,
                query=f"Definition af {procedure}",
                type=SubqueryType.DEFINITION,
                priority="high",
                search_strategy="semantic",
                dependencies=[],
                estimated_complexity=0.3,
                metadata={"procedure": procedure}
            ),
            SubQuery(
                id=2,
                query=f"Proces for {procedure}",
                type=SubqueryType.PROCEDURE,
                priority="high",
                search_strategy="semantic",
                dependencies=[1],
                estimated_complexity=0.6,
                metadata={"procedure": procedure}
            )
        ]
        
        return sub_queries
    
    def _decompose_general(self, query: str, analysis: QueryAnalysis) -> List[SubQuery]:
        """General decomposition for complex queries"""
        from .subquery_generator import SubQuery, SubqueryType
        
        # Create basic decomposition based on analysis
        sub_queries = []
        
        # Always start with definitions if legal entities are detected
        if analysis.legal_entities:
            for i, entity in enumerate(analysis.legal_entities[:2]):  # Limit to 2
                sub_queries.append(SubQuery(
                    id=len(sub_queries) + 1,
                    query=f"Hvad er {entity}?",
                    type=SubqueryType.DEFINITION,
                    priority="high",
                    search_strategy="semantic",
                    dependencies=[],
                    estimated_complexity=0.3,
                    metadata={"entity": entity}
                ))
        
        # Add procedure if needed
        if analysis.requires_procedure:
            sub_queries.append(SubQuery(
                id=len(sub_queries) + 1,
                query=f"Hvordan {query.lower().replace('hvordan', '').strip()}",
                type=SubqueryType.PROCEDURE,
                priority="medium",
                search_strategy="semantic",
                dependencies=[sq.id for sq in sub_queries],
                estimated_complexity=0.5,
                metadata={"type": "procedure"}
            ))
        
        return sub_queries
    
    def _decompose_with_gpt4o(self, query: str, analysis: QueryAnalysis, strategy: DecompositionStrategy) -> DecompositionResult:
        """
        Advanced decomposition using GPT-4o-2024-08-06 optimized for Danish legal queries
        """
        if not self.llm_manager:
            raise ValueError("LLM Manager not available for GPT-4o decomposition")
        
        # Build intelligent prompt for GPT-4o
        prompt = self._build_gpt4o_prompt(query, analysis, strategy)
        
        # Configure GPT-4o for legal precision
        config = {
            "model": "gpt-4o-2024-08-06",
            "temperature": 0.1,  # Low temperature for consistent legal analysis
            "max_tokens": 1500,
            "response_format": {"type": "json_object"}
        }
        
        try:
            response = self.llm_manager.generate(
                prompt=prompt,
                system_prompt="Du er en ekspert i dansk skatteret og juridisk analyse. Din opgave er at opdele komplekse juridiske spørgsmål i præcise, kontekst-bevarede subspørgsmål. SPØRGSMÅL: "{query}" KONTEKST: - Kompleksitet: {analysis.complexity.complexity.value} - Juridiske entiteter: {', '.join(analysis.legal_entities) if analysis.legal_entities else 'ingen identificeret'} - Strategi hint: {strategy.value} - Kræver procedure: {analysis.requires_procedure} - Kræver definition: {analysis.requires_definition} 🚨 KRITISKE REGLER FOR FAKTUEL BEVARELSE: ⚠️ VIGTIGT: Alle subspørgsmål SKAL bevare ALLE faktuelle detaljer fra det originale spørgsmål! KATEGORIER AF FAKTUELLE DETALJER DER SKAL BEVARES: 🕐 TIDSPERIODER: Specifikke måneder, dage, år, indkomstperioder �� GEOGRAFISKE: Lande, regioner, "udlandet", "fremmed stat" 👔 SITUATIONER: Ansættelsesforhold, kontrakttyper, roller 💻 METODER/PLATFORME: Digitale platforme, systemer, formidlere 🏠 EJENDOMSTYPER: Helårsbolig, fritidsbolig, erhvervsejendom 💰 INDKOMSTKILDER: Løn, honorar, pension, lejeindtægt 📋 JURIDISKE REFERENCER: Specifikke love, paragraffer, stykker 💼 VIRKSOMHEDSTYPER: Selskab, enkeltmandsvirksomhed, koncern 🔢 BELØB/PROCENTER: Specifikke tal, grænser, satser DANSKE JURIDISKE OMRÅDER: - Love: kildeskatteloven, ligningsloven, selskabsskatteloven, momsloven - Begreber: skattepligt, fradrag, maskeret udbytte, goodwill, afskrivninger - Enheder: selskab, person, virksomhed, koncern OPGAVE: Opret 2-4 præcise subspørgsmål der: 1. ✅ BEVARER ALLE faktuelle detaljer fra det originale spørgsmål 2. ✅ BEVARER juridisk kontekst 3. ✅ Er optimeret til søgning i danske juridiske dokumenter  4. ✅ Bruger korrekt dansk juridisk terminologi 5. ✅ Følger logisk progression (definitioner → procedurer → anvendelse) 6. ✅ Hver subquery skal kunne søges selvstændigt med KOMPLET kontekst SVAR FORMAT (JSON): {{ "type": "comparison|procedural|conditional|multi_concept|regulatory", "reasoning": "Kort forklaring af decomposition strategi", "factual_preservation": "Hvilke faktuelle detaljer der er bevaret", "subqueries": [ {{ "id": 1, "query": "Præcist subspørgsmål med ALLE faktuelle detaljer bevaret", "type": "definition|procedure|comparison|calculation|condition", "priority": "high|medium|low", "legal_focus": "specifik juridisk fokus", "dependencies": [], "complexity": 0.1-1.0, "factual_details_preserved": ["liste af bevarede detaljer"] }} ] }} EKSEMPEL - Generisk principe for faktuel bevarelse: ❌ FORKERT (mister faktuelle detaljer): Original: "Person arbejder i [SPECIFIKT LAND] i [SPECIFIK PERIODE] og [SPECIFIK AKTIVITET]" Subquery: "Generelle skattebestemmelser for udlandsarbejde" ✅ KORREKT (bevarer faktuelle detaljer): Original: "Person arbejder i [SPECIFIKT LAND] i [SPECIFIK PERIODE] og [SPECIFIK AKTIVITET]"   Subquery: "Skattebestemmelser for person der arbejder i [SPECIFIKT LAND] i [SPECIFIK PERIODE] og [SPECIFIK AKTIVITET]" EKSEMPEL - Paragraf sammenligning: {{ "type": "comparison", "reasoning": "Direkte paragraf sammenligning kræver indhold af begge paragraffer", "factual_preservation": "Specifikke paragraffer og lov bevaret", "subqueries": [ {{ "id": 1, "query": "Indhold af [SPECIFIK LAW] § [X]", "type": "definition", "priority": "high", "legal_focus": "paragraf indhold", "dependencies": [], "complexity": 0.4, "factual_details_preserved": ["§ X", "specifik lov"] }} ] }} Analyser nu det givne spørgsmål og returner JSON med ALLE faktuelle detaljer bevaret:"""
        
        return prompt
    
    def _parse_gpt4o_response(self, response: str) -> dict:
        """Parse and validate GPT-4o JSON response"""
        import json
        
        try:
            # Clean response
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            
            data = json.loads(response.strip())
            
            # Validate structure
            if "subqueries" not in data:
                raise ValueError("Missing 'subqueries' in response")
            
            return data
            
        except json.JSONDecodeError as e:
            if self.verbose:
                print(f"   ❌ JSON parsing failed: {e}")
            raise ValueError(f"Invalid JSON from GPT-4o: {e}")
    
    def _create_gpt4o_subqueries(self, data: dict, original_query: str) -> List[SubQuery]:
        """Convert GPT-4o data to SubQuery objects"""
        from .subquery_generator import SubQuery, SubqueryType
        
        sub_queries = []
        type_mapping = {
            "definition": SubqueryType.DEFINITION,
            "procedure": SubqueryType.PROCEDURE, 
            "comparison": SubqueryType.COMPARISON,
            "calculation": SubqueryType.CALCULATION
        }
        
        for sq_data in data["subqueries"]:
            subquery_type = type_mapping.get(sq_data.get("type", "definition"), SubqueryType.DEFINITION)
            
            sub_queries.append(SubQuery(
                id=sq_data["id"],
                query=sq_data["query"],
                type=subquery_type,
                priority=sq_data.get("priority", "medium"),
                search_strategy="semantic",
                dependencies=sq_data.get("dependencies", []),
                estimated_complexity=sq_data.get("complexity", 0.5),
                metadata={
                    "gpt4o_generated": True,
                    "legal_focus": sq_data.get("legal_focus", ""),
                    "original_query": original_query
                }
            ))
        
        return sub_queries
    
    def _create_execution_plan(self, decomposition: DecompositionResult) -> ExecutionPlan:
        """
        Create execution plan with dependency management and parallel optimization
        """
        if not decomposition.needs_decomposition:
            return ExecutionPlan(
                layers=[],
                total_subqueries=0,
                estimated_time=0.5,  # Direct query time
                requires_parallel=False,
                metadata={"type": "direct"}
            )
        
        # Group subqueries into execution layers based on dependencies
        layers = self._create_execution_layers(decomposition.sub_queries)
        
        # Estimate execution time
        estimated_time = sum(
            max(sq.estimated_complexity for sq in layer.subqueries) 
            for layer in layers
        ) * 2.0  # Factor for search time
        
        return ExecutionPlan(
            layers=layers,
            total_subqueries=len(decomposition.sub_queries),
            estimated_time=estimated_time,
            requires_parallel=len(decomposition.sub_queries) > 1,
            metadata={
                "layer_count": len(layers),
                "max_parallel": max(len(layer.subqueries) for layer in layers) if layers else 0
            }
        )
    
    def _create_execution_layers(self, sub_queries: List[SubQuery]) -> List[ExecutionLayer]:
        """
        Create execution layers based on dependencies between subqueries
        """
        if not sub_queries:
            return []
        
        layers = []
        remaining_queries = sub_queries.copy()
        executed_ids = set()
        layer_num = 0
        
        while remaining_queries:
            current_layer = []
            
            # Find queries with satisfied dependencies
            for sq in remaining_queries.copy():
                if all(dep_id in executed_ids for dep_id in sq.dependencies):
                    current_layer.append(sq)
                    remaining_queries.remove(sq)
                    executed_ids.add(sq.id)
            
            # If no queries can be executed, break dependency cycle
            if not current_layer and remaining_queries:
                # Add first remaining query to break cycle
                sq = remaining_queries.pop(0)
                current_layer.append(sq)
                executed_ids.add(sq.id)
            
            if current_layer:
                layers.append(ExecutionLayer(
                    subqueries=current_layer,
                    layer_number=layer_num,
                    dependencies_satisfied=True
                ))
                layer_num += 1
        
        return layers
    
    def _create_fallback_plan(self, query: str, error: str) -> 'DecompositionPlan':
        """Create a fallback plan when processing fails"""
        from .complexity_detector import ComplexityAnalysis, QueryComplexity
        
        # Create minimal analysis
        analysis = QueryAnalysis(
            query=query,
                        complexity=ComplexityAnalysis(
                complexity=QueryComplexity.SIMPLE,
                confidence=0.5,
                factors={},
                reasoning="Fallback analysis due to processing error",
                recommended_approach="semantic_search"
            ),
            paragraph_references=[],
            stykke_references=[],
            nummer_references=[],
            law_filter=None,
            legal_entities=[],
            query_intent="unknown",
            question_type="general",
            requires_definition=False,
            requires_procedure=False,
            requires_calculation=False,
            recommended_search_strategy="semantic",
            recommended_retrieval_limit=5,
            requires_multihop=False,
            confidence=0.5,
            analysis_time=0.0,
            metadata={"error": error}
        )
        
        # Create direct decomposition
        decomposition = DecompositionResult(
            original_query=query,
            complexity_score=0.5,
            needs_decomposition=False,
            sub_queries=[],
            synthesis_strategy="direct",
            expected_sources=(2, 5),
            decomposition_confidence=0.5,
            reasoning=f"Fallback plan due to error: {error}",
            metadata={"error": error}
        )
        
        # Create simple execution plan
        execution_plan = ExecutionPlan(
            layers=[],
            total_subqueries=0,
            estimated_time=1.0,
            requires_parallel=False,
            metadata={"type": "fallback", "error": error}
        )
        
        return DecompositionPlan(
            query=query,
            analysis=analysis,
            strategy=DecompositionStrategy.DIRECT,
            decomposition=decomposition,
            execution_plan=execution_plan,
            processing_time=0.0,
            config=self.config
        )

@dataclass
class DecompositionPlan:
    """
    Complete decomposition plan ready for execution
    """
    query: str
    analysis: QueryAnalysis
    strategy: DecompositionStrategy
    decomposition: DecompositionResult
    execution_plan: ExecutionPlan
    processing_time: float
    config: DecompositionConfig
    
    def needs_decomposition(self) -> bool:
        """Check if query needs decomposition"""
        return self.decomposition.needs_decomposition
    
    def get_subqueries(self) -> List[SubQuery]:
        """Get all subqueries"""
        return self.decomposition.sub_queries
    
    def get_execution_layers(self) -> List[ExecutionLayer]:
        """Get execution layers"""
        return self.execution_plan.layers
    
    def estimated_execution_time(self) -> float:
        """Get estimated execution time"""
        return self.execution_plan.estimated_time