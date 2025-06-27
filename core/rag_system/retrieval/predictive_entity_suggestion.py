#!/usr/bin/env python3
"""
Predictive Entity Suggestion - Phase 8 Step 3 Implementation
Implements AI-guided entity discovery and suggestion for enhanced legal reasoning
"""

from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass
from enum import Enum
import json
import logging
import time
import re

# Import existing components
from core.retrieval.multi_domain_graph_retriever import MultiDomainGraphRetriever, MultiDomainSearchResult
from core.retrieval.advanced_path_traversal import AdvancedPathTraversal, PathAnalysisResult
from core.llm.model_interfaces import OpenAIInterface
from core.llm.llm_config import LLMConfig, LLMModel

logger = logging.getLogger(__name__)

class SuggestionType(Enum):
    """Types of entity suggestions"""
    RELATED_ENTITY = "RELATED_ENTITY"        # Entities related to current query
    COMPLEMENTARY = "COMPLEMENTARY"          # Entities that complement current analysis
    ALTERNATIVE = "ALTERNATIVE"              # Alternative entities to consider
    PREREQUISITE = "PREREQUISITE"            # Entities that must be considered first
    CONSEQUENCE = "CONSEQUENCE"              # Entities that follow from current analysis
    CROSS_REFERENCE = "CROSS_REFERENCE"      # Cross-references to other laws

class SuggestionConfidence(Enum):
    """Confidence levels for suggestions"""
    HIGH = "HIGH"           # >0.8 confidence
    MEDIUM = "MEDIUM"       # 0.5-0.8 confidence
    LOW = "LOW"             # 0.3-0.5 confidence
    EXPLORATORY = "EXPLORATORY"  # <0.3 confidence, worth exploring

@dataclass
class EntitySuggestion:
    """Represents a suggested entity for exploration"""
    entity_id: str
    entity_type: str
    domain: str
    suggestion_type: SuggestionType
    confidence: SuggestionConfidence
    confidence_score: float
    reasoning: str
    legal_basis: str
    related_entities: List[str]
    potential_impact: str

@dataclass
class SuggestionContext:
    """Context for generating suggestions"""
    current_query: str
    current_entities: List[str]
    analysis_goal: str
    domain_focus: Optional[str]
    complexity_level: str
    user_expertise: str  # beginner, intermediate, expert

@dataclass
class PredictiveSuggestionResult:
    """Result of predictive entity suggestion"""
    query: str
    context: SuggestionContext
    suggestions: List[EntitySuggestion]
    suggestion_statistics: Dict[str, Any]
    reasoning_explanation: str
    execution_time: float

class PredictiveEntitySuggestion:
    """
    Phase 8 Step 3: Predictive Entity Suggestion
    
    Implements AI-guided entity discovery:
    - Context-aware entity suggestions
    - Legal reasoning-based recommendations
    - Cross-domain entity discovery
    - Adaptive suggestion ranking
    - Expert knowledge integration
    """
    
    def __init__(self, multi_domain_retriever: MultiDomainGraphRetriever,
                 path_traversal: AdvancedPathTraversal, verbose: bool = False):
        self.multi_domain_retriever = multi_domain_retriever
        self.path_traversal = path_traversal
        self.verbose = verbose
        
        # Initialize LLM for AI-guided suggestions
        self.llm_config = LLMConfig(
            model=LLMModel.GPT4O,
            temperature=0.3,  # Lower temperature for more focused suggestions
            max_tokens=1000
        )
        self.llm = OpenAIInterface(self.llm_config, self.llm_config.model)
        
        # Suggestion configuration
        self.max_suggestions = 10
        self.min_confidence = 0.3
        
        # Knowledge base for legal entity relationships
        self.legal_knowledge_base = self._initialize_legal_knowledge_base()
        
        if self.verbose:
            logger.info("🔮 Predictive Entity Suggestion initialized")
    
    def _initialize_legal_knowledge_base(self) -> Dict[str, Any]:
        """Initialize knowledge base of legal entity relationships"""
        return {
            "common_patterns": {
                "skattepligt": ["§1", "§2", "§3", "§33A"],
                "udbytte": ["§16A", "§16B", "§65"],
                "transfer_pricing": ["§2", "§3A"],
                "lempelse": ["§33", "§33A", "§33B", "§33C"],
                "kildeskat": ["§65", "§66", "§67"]
            },
            "cross_law_connections": {
                "ligningsloven": {
                    "§33A": ["KSL §1", "KSL §2"],
                    "§16A": ["KSL §65", "KSL §66"],
                    "§2": ["KSL §2", "KSL §3"]
                },
                "kildeskatteloven": {
                    "§1": ["LGL §33A", "LGL §2"],
                    "§65": ["LGL §16A", "LGL §16B"],
                    "§2": ["LGL §2", "LGL §3A"]
                }
            },
            "prerequisite_chains": {
                "§33A": ["§1"],  # Udlandslempelse requires skattepligt
                "§16A": ["§1"],  # Udbytte requires skattepligt
                "§65": ["§1"]    # Kildeskat requires skattepligt
            }
        }
    
    def suggest_entities(self, context: SuggestionContext) -> PredictiveSuggestionResult:
        """
        Main entity suggestion method
        
        Args:
            context: Context for generating suggestions
            
        Returns:
            PredictiveSuggestionResult with AI-guided suggestions
        """
        if self.verbose:
            logger.info(f"🔮 Predictive Entity Suggestion: '{context.current_query}'")
        
        start_time = time.time()
        
        try:
            # Step 1: Analyze current context and entities
            context_analysis = self._analyze_suggestion_context(context)
            
            # Step 2: Generate AI-guided suggestions
            ai_suggestions = self._generate_ai_suggestions(context, context_analysis)
            
            # Step 3: Knowledge-based enhancement
            enhanced_suggestions = self._enhance_with_knowledge_base(ai_suggestions, context)
            
            # Step 4: Cross-domain discovery
            cross_domain_suggestions = self._discover_cross_domain_entities(enhanced_suggestions, context)
            
            # Step 5: Ranking and filtering
            final_suggestions = self._rank_and_filter_suggestions(cross_domain_suggestions, context)
            
            # Step 6: Generate explanation
            reasoning_explanation = self._generate_reasoning_explanation(final_suggestions, context)
            
            # Step 7: Calculate statistics
            statistics = self._calculate_suggestion_statistics(final_suggestions)
            
            execution_time = time.time() - start_time
            
            result = PredictiveSuggestionResult(
                query=context.current_query,
                context=context,
                suggestions=final_suggestions,
                suggestion_statistics=statistics,
                reasoning_explanation=reasoning_explanation,
                execution_time=execution_time
            )
            
            if self.verbose:
                logger.info(f"✅ Predictive suggestions completed: {len(final_suggestions)} suggestions in {execution_time:.2f}s")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Predictive entity suggestion failed: {e}")
            return PredictiveSuggestionResult(
                query=context.current_query,
                context=context,
                suggestions=[],
                suggestion_statistics={},
                reasoning_explanation="Suggestion generation failed",
                execution_time=time.time() - start_time
            )
    
    def _analyze_suggestion_context(self, context: SuggestionContext) -> Dict[str, Any]:
        """Analyze the context to understand suggestion needs"""
        analysis = {
            "detected_topics": [],
            "legal_domains": [],
            "complexity_indicators": [],
            "missing_elements": []
        }
        
        # Detect legal topics from query
        query_lower = context.current_query.lower()
        for topic, entities in self.legal_knowledge_base["common_patterns"].items():
            if topic in query_lower:
                analysis["detected_topics"].append(topic)
        
        # Detect legal domains
        if "ligningslov" in query_lower or "lgl" in query_lower:
            analysis["legal_domains"].append("ligningsloven")
        if "kildeskattelov" in query_lower or "ksl" in query_lower:
            analysis["legal_domains"].append("kildeskatteloven")
        
        # Analyze complexity
        if len(context.current_entities) > 3:
            analysis["complexity_indicators"].append("multiple_entities")
        if any("§" in entity for entity in context.current_entities):
            analysis["complexity_indicators"].append("specific_paragraphs")
        
        return analysis
    
    def _generate_ai_suggestions(self, context: SuggestionContext, 
                               context_analysis: Dict[str, Any]) -> List[EntitySuggestion]:
        """Generate AI-guided entity suggestions using LLM"""
        suggestions = []
        
        try:
            # Create prompt for LLM
            prompt = self._create_suggestion_prompt(context, context_analysis)
            
            # Get LLM response
            response = self.llm.generate_response(prompt)
            
            # Parse LLM response into suggestions
            parsed_suggestions = self._parse_llm_suggestions(response, context)
            suggestions.extend(parsed_suggestions)
            
        except Exception as e:
            logger.warning(f"⚠️ AI suggestion generation failed: {e}")
            # Fallback to knowledge-based suggestions
            suggestions = self._generate_fallback_suggestions(context)
        
        return suggestions
    
    def _create_suggestion_prompt(self, context: SuggestionContext, 
                                context_analysis: Dict[str, Any]) -> str:
        """Create prompt for LLM-based entity suggestion"""
        prompt = f"""Du er en juridisk AI-ekspert der specialiserer dig i dansk skattelovgivning.

KONTEKST:
- Query: "{context.current_query}"
- Nuværende entities: {context.current_entities}
- Analyse mål: {context.analysis_goal}
- Bruger ekspertise: {context.user_expertise}
- Detekterede emner: {context_analysis.get('detected_topics', [])}
- Juridiske domæner: {context_analysis.get('legal_domains', [])}

OPGAVE:
Foreslå 5-8 relevante juridiske entities (paragraffer, love, begreber) der ville forbedre analysen.

For hver forslag, angiv:
1. Entity ID (fx §33A, §1, etc.)
2. Juridisk domæne (ligningsloven/kildeskatteloven)
3. Forslag type (RELATED_ENTITY/COMPLEMENTARY/PREREQUISITE/etc.)
4. Begrundelse (hvorfor er denne entity relevant?)
5. Confidence (HIGH/MEDIUM/LOW)

Format dit svar som JSON:
{{
  "suggestions": [
    {{
      "entity_id": "§33A",
      "domain": "ligningsloven",
      "suggestion_type": "RELATED_ENTITY",
      "reasoning": "Udlandslempelse er direkte relevant for...",
      "confidence": "HIGH"
    }}
  ]
}}"""
        
        return prompt
    
    def _parse_llm_suggestions(self, llm_response: str, context: SuggestionContext) -> List[EntitySuggestion]:
        """Parse LLM response into EntitySuggestion objects"""
        suggestions = []
        
        try:
            # Try to parse JSON response
            response_data = json.loads(llm_response)
            
            for suggestion_data in response_data.get("suggestions", []):
                suggestion = EntitySuggestion(
                    entity_id=suggestion_data.get("entity_id", ""),
                    entity_type="paragraph",  # Default
                    domain=suggestion_data.get("domain", "unknown"),
                    suggestion_type=SuggestionType(suggestion_data.get("suggestion_type", "RELATED_ENTITY")),
                    confidence=SuggestionConfidence(suggestion_data.get("confidence", "MEDIUM")),
                    confidence_score=self._confidence_to_score(suggestion_data.get("confidence", "MEDIUM")),
                    reasoning=suggestion_data.get("reasoning", ""),
                    legal_basis="AI-generated suggestion",
                    related_entities=[],
                    potential_impact="To be determined"
                )
                suggestions.append(suggestion)
                
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            logger.warning(f"⚠️ Failed to parse LLM suggestions: {e}")
            # Fallback to text parsing
            suggestions = self._parse_text_suggestions(llm_response, context)
        
        return suggestions
    
    def _confidence_to_score(self, confidence_str: str) -> float:
        """Convert confidence string to numerical score"""
        confidence_map = {
            "HIGH": 0.9,
            "MEDIUM": 0.7,
            "LOW": 0.5,
            "EXPLORATORY": 0.3
        }
        return confidence_map.get(confidence_str, 0.5)
    
    def _parse_text_suggestions(self, text: str, context: SuggestionContext) -> List[EntitySuggestion]:
        """Fallback text parsing for LLM suggestions"""
        suggestions = []
        
        # Simple regex to find paragraph references
        paragraph_pattern = r'§\s*(\d+[A-Z]*)'
        matches = re.findall(paragraph_pattern, text)
        
        for match in matches[:5]:  # Limit to 5 suggestions
            entity_id = f"§{match}"
            if entity_id not in context.current_entities:
                suggestion = EntitySuggestion(
                    entity_id=entity_id,
                    entity_type="paragraph",
                    domain="ligningsloven",  # Default
                    suggestion_type=SuggestionType.RELATED_ENTITY,
                    confidence=SuggestionConfidence.MEDIUM,
                    confidence_score=0.6,
                    reasoning="Extracted from AI response",
                    legal_basis="Text analysis",
                    related_entities=[],
                    potential_impact="Potential relevance"
                )
                suggestions.append(suggestion)
        
        return suggestions
    
    def _generate_fallback_suggestions(self, context: SuggestionContext) -> List[EntitySuggestion]:
        """Generate fallback suggestions using knowledge base"""
        suggestions = []
        
        # Use knowledge base patterns
        for topic, entities in self.legal_knowledge_base["common_patterns"].items():
            if topic in context.current_query.lower():
                for entity in entities[:3]:  # Limit to 3 per topic
                    if entity not in context.current_entities:
                        suggestion = EntitySuggestion(
                            entity_id=entity,
                            entity_type="paragraph",
                            domain="ligningsloven",
                            suggestion_type=SuggestionType.RELATED_ENTITY,
                            confidence=SuggestionConfidence.MEDIUM,
                            confidence_score=0.6,
                            reasoning=f"Related to topic: {topic}",
                            legal_basis="Knowledge base pattern",
                            related_entities=[],
                            potential_impact="Topic-based relevance"
                        )
                        suggestions.append(suggestion)
        
        return suggestions
    
    def _enhance_with_knowledge_base(self, suggestions: List[EntitySuggestion], 
                                   context: SuggestionContext) -> List[EntitySuggestion]:
        """Enhance suggestions with knowledge base information"""
        # For now, return as-is
        # Future enhancement: add prerequisite chains, cross-references, etc.
        return suggestions
    
    def _discover_cross_domain_entities(self, suggestions: List[EntitySuggestion], 
                                      context: SuggestionContext) -> List[EntitySuggestion]:
        """Discover cross-domain entities based on current suggestions"""
        cross_domain_suggestions = suggestions.copy()
        
        # Add cross-law connections
        for suggestion in suggestions:
            entity_id = suggestion.entity_id
            domain = suggestion.domain
            
            # Look for cross-law connections
            cross_connections = self.legal_knowledge_base["cross_law_connections"].get(domain, {})
            if entity_id in cross_connections:
                for connected_entity in cross_connections[entity_id]:
                    # Create cross-domain suggestion
                    cross_suggestion = EntitySuggestion(
                        entity_id=connected_entity,
                        entity_type="paragraph",
                        domain="kildeskatteloven" if domain == "ligningsloven" else "ligningsloven",
                        suggestion_type=SuggestionType.CROSS_REFERENCE,
                        confidence=SuggestionConfidence.MEDIUM,
                        confidence_score=0.7,
                        reasoning=f"Cross-reference from {entity_id}",
                        legal_basis="Cross-law connection",
                        related_entities=[entity_id],
                        potential_impact="Cross-domain coordination"
                    )
                    cross_domain_suggestions.append(cross_suggestion)
        
        return cross_domain_suggestions
    
    def _rank_and_filter_suggestions(self, suggestions: List[EntitySuggestion], 
                                   context: SuggestionContext) -> List[EntitySuggestion]:
        """Rank and filter suggestions by relevance and confidence"""
        # Remove duplicates
        unique_suggestions = []
        seen_entities = set()
        
        for suggestion in suggestions:
            if suggestion.entity_id not in seen_entities:
                seen_entities.add(suggestion.entity_id)
                unique_suggestions.append(suggestion)
        
        # Filter by minimum confidence
        filtered_suggestions = [s for s in unique_suggestions if s.confidence_score >= self.min_confidence]
        
        # Sort by confidence score
        ranked_suggestions = sorted(filtered_suggestions, key=lambda s: s.confidence_score, reverse=True)
        
        # Limit to max suggestions
        return ranked_suggestions[:self.max_suggestions]
    
    def _generate_reasoning_explanation(self, suggestions: List[EntitySuggestion], 
                                      context: SuggestionContext) -> str:
        """Generate explanation for the suggestions"""
        if not suggestions:
            return "No relevant entity suggestions found for the given context."
        
        explanation_parts = [
            f"Based on the query '{context.current_query}', I suggest {len(suggestions)} relevant entities:",
        ]
        
        # Group by suggestion type
        by_type = {}
        for suggestion in suggestions:
            type_name = suggestion.suggestion_type.value
            if type_name not in by_type:
                by_type[type_name] = []
            by_type[type_name].append(suggestion)
        
        for suggestion_type, type_suggestions in by_type.items():
            explanation_parts.append(f"- {suggestion_type}: {len(type_suggestions)} entities")
        
        return "\n".join(explanation_parts)
    
    def _calculate_suggestion_statistics(self, suggestions: List[EntitySuggestion]) -> Dict[str, Any]:
        """Calculate statistics about the suggestions"""
        if not suggestions:
            return {}
        
        stats = {
            "total_suggestions": len(suggestions),
            "by_confidence": {},
            "by_type": {},
            "by_domain": {},
            "average_confidence": sum(s.confidence_score for s in suggestions) / len(suggestions)
        }
        
        for suggestion in suggestions:
            # Count by confidence
            conf_level = suggestion.confidence.value
            stats["by_confidence"][conf_level] = stats["by_confidence"].get(conf_level, 0) + 1
            
            # Count by type
            sug_type = suggestion.suggestion_type.value
            stats["by_type"][sug_type] = stats["by_type"].get(sug_type, 0) + 1
            
            # Count by domain
            domain = suggestion.domain
            stats["by_domain"][domain] = stats["by_domain"].get(domain, 0) + 1
        
        return stats
    
    def test_predictive_suggestions(self) -> Dict[str, Any]:
        """Test predictive entity suggestion functionality"""
        test_results = {
            "ai_suggestions": False,
            "knowledge_base_suggestions": False,
            "cross_domain_suggestions": False,
            "test_contexts": []
        }
        
        try:
            # Test contexts
            test_contexts = [
                SuggestionContext(
                    current_query="§33A udlandslempelse",
                    current_entities=["§33A"],
                    analysis_goal="Understand udlandslempelse requirements",
                    domain_focus="ligningsloven",
                    complexity_level="medium",
                    user_expertise="intermediate"
                ),
                SuggestionContext(
                    current_query="skattepligt og kildeskat",
                    current_entities=["§1"],
                    analysis_goal="Cross-law analysis",
                    domain_focus=None,
                    complexity_level="high",
                    user_expertise="expert"
                )
            ]
            
            for context in test_contexts:
                try:
                    result = self.suggest_entities(context)
                    
                    test_results["test_contexts"].append({
                        "query": context.current_query,
                        "suggestions_count": len(result.suggestions),
                        "execution_time": result.execution_time,
                        "has_cross_domain": any(s.suggestion_type == SuggestionType.CROSS_REFERENCE for s in result.suggestions),
                        "status": "success"
                    })
                    
                    if result.suggestions:
                        test_results["ai_suggestions"] = True
                        
                        # Check for knowledge base suggestions
                        if any("Knowledge base" in s.legal_basis for s in result.suggestions):
                            test_results["knowledge_base_suggestions"] = True
                        
                        # Check for cross-domain suggestions
                        if any(s.suggestion_type == SuggestionType.CROSS_REFERENCE for s in result.suggestions):
                            test_results["cross_domain_suggestions"] = True
                    
                except Exception as e:
                    test_results["test_contexts"].append({
                        "query": context.current_query,
                        "error": str(e),
                        "status": "failed"
                    })
            
            return test_results
            
        except Exception as e:
            logger.error(f"❌ Predictive suggestion test failed: {e}")
            test_results["error"] = str(e)
            return test_results 