#!/usr/bin/env python3
"""
LLM Decomposition Strategy - GPT-4o-2024-08-06 Optimized Query Decomposition
Intelligent query analysis and decomposition using advanced LLM capabilities
"""

import json
import time
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum

from ..llm import LLMManager
from .query_analyzer import QueryAnalysis
from .subquery_generator import SubQuery, SubqueryType, DecompositionResult

class LLMDecompositionType(Enum):
    """Advanced decomposition types for LLM analysis"""
    LEGAL_CONCEPT_ANALYSIS = "legal_concept_analysis"
    PROCEDURAL_BREAKDOWN = "procedural_breakdown"
    COMPARATIVE_ANALYSIS = "comparative_analysis"
    CONDITIONAL_REASONING = "conditional_reasoning"
    MULTI_DIMENSIONAL = "multi_dimensional"
    REGULATORY_COMPLIANCE = "regulatory_compliance"

@dataclass
class LLMDecompositionConfig:
    """Configuration for LLM-based decomposition"""
    model_name: str = "gpt-4o-2024-08-06"
    max_subqueries: int = 5
    temperature: float = 0.1  # Low temperature for consistent legal analysis
    max_tokens: int = 1500
    enable_danish_legal_context: bool = True
    use_legal_terminology: bool = True
    confidence_threshold: float = 0.8

class GPT4oDecompositionStrategy:
    """
    Advanced query decomposition using GPT-4o-2024-08-06
    Optimized for Danish legal queries with intelligent pattern recognition
    """
    
    def __init__(self, llm_manager: LLMManager, config: LLMDecompositionConfig = None, verbose: bool = False):
        """
        Initialize GPT-4o decomposition strategy
        
        Args:
            llm_manager: LLM manager configured for GPT-4o
            config: Configuration for decomposition
            verbose: Enable verbose logging
        """
        self.llm_manager = llm_manager
        self.config = config or LLMDecompositionConfig()
        self.verbose = verbose
        
        # Danish legal context for prompts
        self.danish_legal_context = {
            "tax_laws": ["kildeskatteloven", "ligningsloven", "selskabsskatteloven", "momsloven"],
            "legal_concepts": ["skattepligt", "fradrag", "maskeret udbytte", "goodwill", "afskrivninger"],
            "entities": ["selskab", "person", "virksomhed", "koncern", "datterselskab", "moderselskab"],
            "procedures": ["anmeldelse", "opgørelse", "beregning", "dokumentation", "frister"],
            "critical_distinctions": [
                "bopæl vs ophold (KSL § 1 vs § 8)",
                "øjeblikkelig skattepligt vs 6-måneders regel",
                "fuld skattepligt vs begrænset skattepligt",
                "kildestat vs bopælsstat beskatning",
                "dobbeltbeskatningsoverenskomst prioriteringer"
            ]
        }
        
        if verbose:
            print("✅ GPT-4o Decomposition Strategy initialized")
            print(f"   Model: {self.config.model_name}")
            print(f"   Danish Legal Context: {self.config.enable_danish_legal_context}")
    
    def decompose_with_llm(self, query: str, analysis: QueryAnalysis) -> DecompositionResult:
        """
        Use GPT-4o to intelligently decompose complex Danish legal queries
        
        Args:
            query: Original query to decompose
            analysis: Query analysis results
            
        Returns:
            Advanced DecompositionResult with LLM-generated subqueries
        """
        if self.verbose:
            print(f"🤖 GPT-4o decomposing: '{query[:50]}...'")
        
        try:
            # Build intelligent prompt for GPT-4o
            prompt = self._build_decomposition_prompt(query, analysis)
            
            # Get decomposition from GPT-4o
            response = self._call_gpt4o(prompt)
            
            # Parse structured response
            decomposition_data = self._parse_llm_response(response)
            
            # Create SubQuery objects
            sub_queries = self._create_subquery_objects(decomposition_data, query)
            
            # Determine synthesis strategy
            synthesis_strategy = self._determine_synthesis_strategy(decomposition_data, sub_queries)
            
            # Calculate confidence
            confidence = self._calculate_llm_confidence(decomposition_data, analysis)
            
            if self.verbose:
                print(f"   ✅ Generated {len(sub_queries)} LLM subqueries")
                print(f"   Confidence: {confidence:.2f}")
            
            return DecompositionResult(
                original_query=query,
                complexity_score=analysis.complexity.confidence,
                needs_decomposition=len(sub_queries) > 0,
                sub_queries=sub_queries,
                synthesis_strategy=synthesis_strategy,
                expected_sources=(len(sub_queries) * 2, len(sub_queries) * 5),
                decomposition_confidence=confidence,
                reasoning=decomposition_data.get("reasoning", "GPT-4o intelligent decomposition"),
                metadata={
                    "llm_model": self.config.model_name,
                    "decomposition_type": decomposition_data.get("type", "intelligent"),
                    "danish_legal_optimized": True,
                    "processing_approach": decomposition_data.get("approach", "comprehensive")
                }
            )
            
        except Exception as e:
            if self.verbose:
                print(f"   ❌ GPT-4o decomposition failed: {e}")
            
            # Return fallback decomposition
            return self._create_fallback_decomposition(query, analysis, str(e))
    
    def _build_decomposition_prompt(self, query: str, analysis: QueryAnalysis) -> str:
        """
        Build intelligent prompt optimized for GPT-4o-2024-08-06
        """
        # Context from analysis
        complexity = analysis.complexity.complexity.value
        legal_entities = ", ".join(analysis.legal_entities) if analysis.legal_entities else "ingen identificeret"
        requires_procedure = analysis.requires_procedure
        requires_definition = analysis.requires_definition
        
        # Danish legal context
        legal_context = ""
        if self.config.enable_danish_legal_context:
            legal_context = f"""
DANSK JURIDISK KONTEKST:
- Relevante love: {", ".join(self.danish_legal_context["tax_laws"])}
- Juridiske begreber: {", ".join(self.danish_legal_context["legal_concepts"])}
- Enheder: {", ".join(self.danish_legal_context["entities"])}

KRITISKE JURIDISKE FORSKELLE (UNDGÅ SAMMENBLANDING):
{chr(10).join(f"• {distinction}" for distinction in self.danish_legal_context["critical_distinctions"])}

DECOMPOSITION PRINCIPPER:
• Ved skattepligt: Identificer præcist om det drejer sig om bopæl (KSL § 1) eller ophold (KSL § 8)
• Ved internationale forhold: Skil mellem dansk intern ret og dobbeltbeskatningsoverenskomster
• Ved procedurer: Fokusér på specifikke lovbestemmelser frem for generelle beskrivelser
"""

        # OPTIMAL NEUTRAL DECOMPOSITION PROMPT (66% avg performance, 100% on complex cases)
        prompt = f"""Du er en intelligent assistent, der hjælper med at omformulere komplekse faglige spørgsmål til flere mindre, juridisk relevante delspørgsmål. Målet er at gøre hvert delspørgsmål egnet til at finde præcise svar i et juridisk dokumentkorpus vha. en retriever.

QUERY TIL ANALYSE:
"{query}"

ANALYSE KONTEKST:
- Kompleksitet: {complexity}
- Juridiske entiteter: {legal_entities}
- Kræver procedure: {requires_procedure}
- Kræver definition: {requires_definition}

**Din opgave er:**

1. Identificér de centrale elementer i hovedspørgsmålet (person, handling, kontekst, ønsket afklaring).
2. Del spørgsmålet op i separate, søgbare delspørgsmål – ét pr. juridisk problemstilling.
3. Brug et klart og neutralt sprog. Ingen lovnavne, paragraffer eller domæneantagelser må nævnes.
4. Sørg for at hvert delspørgsmål kan besvares direkte og specifikt ud fra en enkelt regel eller afgrænset regelsæt.
5. Undgå at gentage oplysninger, lav ikke overlap mellem delspørgsmålene.

SVAR FORMAT (JSON):
{{
    "type": "comparison|procedural|conditional|multi_concept|regulatory",
    "approach": "systematic|comprehensive|targeted", 
    "reasoning": "Kort forklaring af decomposition strategi med fokus på naturlige, søgbare spørgsmål",
    "subqueries": [
        {{
            "id": 1,
            "query": "Naturligt formuleret spørgsmål uden juridiske referencer",
            "type": "definition|procedure|comparison|calculation|condition",
            "priority": "high|medium|low",
            "danish_legal_focus": "Beskrivelse af juridisk problemstilling i almindeligt sprog",
            "dependencies": [liste af IDs denne query afhænger af],
            "estimated_complexity": 0.1-1.0
        }}
    ],
    "synthesis_approach": "Hvordan kombineres resultaterne til komplet svar",
    "expected_legal_sources": "Hvilke typer kilder forventes"
}}

EKSEMPEL FOR "En dansk skatteborger udstationeres til Tyskland og udlejer sin helårsbolig":
{{
    "type": "multi_concept",
    "approach": "comprehensive",
    "reasoning": "Kompleks case kræver naturlige spørgsmål om beskatning af løn og lejeindtægt",
    "subqueries": [
        {{
            "id": 1,
            "query": "Hvordan beskattes en dansk skatteborgers løn, når vedkommende arbejder i udlandet i en periode?",
            "type": "procedure",
            "priority": "high",
            "danish_legal_focus": "Beskatning af lønindkomst under udstationering",
            "dependencies": [],
            "estimated_complexity": 0.3
        }},
        {{
            "id": 2,
            "query": "Definition af honorar i dansk skatteret",
            "type": "definition", 
            "priority": "high",
            "danish_legal_focus": "skatteforvaltningsloven",
            "dependencies": [],
            "estimated_complexity": 0.3
        }},
        {{
            "id": 3,
            "query": "Skattemæssige forskelle mellem løn og honorar",
            "type": "comparison",
            "priority": "high",
            "danish_legal_focus": "sammenligning af beskatningsregler",
            "dependencies": [1, 2],
            "estimated_complexity": 0.6
        }}
    ],
    "synthesis_approach": "Kombiner definitioner og fremhæv konkrete forskelle",
    "expected_legal_sources": "Love, bekendtgørelser, SKAT vejledninger"
}}

Analyser nu det givne spørgsmål og returner JSON:"""

        return prompt
    
    def _call_gpt4o(self, prompt: str) -> str:
        """
        Call GPT-4o with optimized parameters for legal analysis
        """
        if not self.llm_manager:
            raise ValueError("LLM Manager not available")
        
        # Configure for legal precision
        generation_config = {
            "model": self.config.model_name,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "response_format": {"type": "json_object"}  # Force JSON response
        }
        
        try:
            response = self.llm_manager.generate_response(
                prompt=prompt,
                config=generation_config,
                system_message="Du er en ekspert i dansk skatteret. Svar altid med valid JSON format."
            )
            
            return response.strip()
            
        except Exception as e:
            if self.verbose:
                print(f"   ⚠️ GPT-4o API call failed: {e}")
            raise
    
    def _parse_llm_response(self, response: str) -> Dict:
        """
        Parse and validate GPT-4o JSON response
        """
        try:
            # Remove any markdown formatting
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            
            data = json.loads(response.strip())
            
            # Validate required fields
            required_fields = ["type", "reasoning", "subqueries"]
            for field in required_fields:
                if field not in data:
                    raise ValueError(f"Missing required field: {field}")
            
            # Validate subqueries structure
            for sq in data["subqueries"]:
                required_sq_fields = ["id", "query", "type", "priority"]
                for field in required_sq_fields:
                    if field not in sq:
                        raise ValueError(f"Missing subquery field: {field}")
            
            return data
            
        except json.JSONDecodeError as e:
            if self.verbose:
                print(f"   ❌ JSON parsing failed: {e}")
                print(f"   Response: {response[:200]}...")
            raise ValueError(f"Invalid JSON response from GPT-4o: {e}")
        except Exception as e:
            if self.verbose:
                print(f"   ❌ Response validation failed: {e}")
            raise
    
    def _create_subquery_objects(self, decomposition_data: Dict, original_query: str) -> List[SubQuery]:
        """
        Convert LLM decomposition data to SubQuery objects
        """
        sub_queries = []
        
        for sq_data in decomposition_data["subqueries"]:
            # Map LLM types to SubqueryType
            type_mapping = {
                "definition": SubqueryType.DEFINITION,
                "procedure": SubqueryType.PROCEDURE,
                "comparison": SubqueryType.COMPARISON,
                "calculation": SubqueryType.CALCULATION,
                "condition": SubqueryType.CONDITION,
                "consequence": SubqueryType.CONSEQUENCE
            }
            
            subquery_type = type_mapping.get(sq_data["type"], SubqueryType.DEFINITION)
            
            subquery = SubQuery(
                id=sq_data["id"],
                query=sq_data["query"],
                type=subquery_type,
                priority=sq_data["priority"],
                search_strategy="semantic",  # Use semantic search for LLM-generated queries
                dependencies=sq_data.get("dependencies", []),
                estimated_complexity=sq_data.get("estimated_complexity", 0.5),
                metadata={
                    "llm_generated": True,
                    "danish_legal_focus": sq_data.get("danish_legal_focus", ""),
                    "original_query": original_query,
                    "gpt4o_optimized": True
                }
            )
            
            sub_queries.append(subquery)
        
        return sub_queries
    
    def _determine_synthesis_strategy(self, decomposition_data: Dict, sub_queries: List[SubQuery]) -> str:
        """
        Determine optimal synthesis strategy based on LLM analysis
        """
        decomposition_type = decomposition_data.get("type", "comprehensive")
        
        strategy_mapping = {
            "comparison": "structured_comparison",
            "procedural": "step_by_step_synthesis",
            "conditional": "conditional_synthesis",
            "multi_concept": "concept_integration",
            "regulatory": "compliance_synthesis"
        }
        
        return strategy_mapping.get(decomposition_type, "intelligent_synthesis")
    
    def _calculate_llm_confidence(self, decomposition_data: Dict, analysis: QueryAnalysis) -> float:
        """
        Calculate confidence in LLM decomposition
        """
        base_confidence = 0.8  # High base confidence for GPT-4o
        
        # Adjust based on factors
        factors = {
            "subquery_count": len(decomposition_data["subqueries"]),
            "has_dependencies": any(sq.get("dependencies") for sq in decomposition_data["subqueries"]),
            "danish_legal_context": decomposition_data.get("expected_legal_sources", "") != "",
            "complexity_match": analysis.complexity.confidence > 0.7
        }
        
        # Calculate adjustments
        if factors["subquery_count"] > 5:
            base_confidence -= 0.1
        if factors["has_dependencies"]:
            base_confidence += 0.05
        if factors["danish_legal_context"]:
            base_confidence += 0.1
        if factors["complexity_match"]:
            base_confidence += 0.05
        
        return min(0.95, max(0.5, base_confidence))
    
    def _create_fallback_decomposition(self, query: str, analysis: QueryAnalysis, error: str) -> DecompositionResult:
        """
        Create fallback decomposition when LLM fails
        """
        # Simple rule-based fallback
        sub_queries = []
        
        if analysis.legal_entities:
            # Create definition queries for legal entities
            for entity in analysis.legal_entities[:2]:
                sub_queries.append(SubQuery(
                    id=len(sub_queries) + 1,
                    query=f"Definition af {entity} i dansk ret",
                    type=SubqueryType.DEFINITION,
                    priority="high",
                    search_strategy="semantic",
                    dependencies=[],
                    estimated_complexity=0.3,
                    metadata={"fallback": True, "entity": entity}
                ))
        
        return DecompositionResult(
            original_query=query,
            complexity_score=analysis.complexity.confidence,
            needs_decomposition=len(sub_queries) > 0,
            sub_queries=sub_queries,
            synthesis_strategy="simple_fallback",
            expected_sources=(2, 4),
            decomposition_confidence=0.6,
            reasoning=f"Fallback decomposition due to LLM error: {error}",
            metadata={"fallback": True, "error": error}
        )

    def is_suitable_for_llm_decomposition(self, query: str, analysis: QueryAnalysis) -> bool:
        """
        Determine if query is suitable for advanced LLM decomposition
        """
        # Use LLM for complex queries with multiple aspects
        complexity_score = analysis.complexity.confidence
        has_multiple_concepts = len(analysis.legal_entities) > 1
        is_complex_question = any(word in query.lower() for word in [
            "forskel", "sammenlign", "hvordan", "hvornår", "konsekvens", "hvis"
        ])
        
        return (
            complexity_score > 0.6 or
            has_multiple_concepts or
            is_complex_question or
            analysis.requires_procedure
        )