"""
MCP Agent Guidance Generator - Phase 1: Bidirectional Memory
Generates strategic guidance for AI agent based on conversation context and query analysis
"""

import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import re

from .mcp_data_models import (
    AgentGuidance, AgentStrategy, UserIntent, QueryComplexity,
    ConversationContext, SearchResult
)
from .conversation_memory import ConversationMemoryEngine

class MCPAgentGuidanceGenerator:
    """
    Advanced agent guidance generator that provides strategic recommendations
    to the AI agent based on conversation context and query analysis
    """
    
    def __init__(self, memory_engine: ConversationMemoryEngine, verbose: bool = False):
        self.memory_engine = memory_engine
        self.verbose = verbose
        self.logger = logging.getLogger(__name__)
        
        # Strategy decision patterns
        self.strategy_patterns = self._load_strategy_patterns()
        
        # Complexity indicators
        self.complexity_indicators = self._load_complexity_indicators()
        
        # Domain expansion rules
        self.domain_expansion_rules = self._load_domain_expansion_rules()
    
    def _load_strategy_patterns(self) -> Dict[AgentStrategy, List[str]]:
        """Load patterns that indicate which agent strategy should be used"""
        return {
            AgentStrategy.DIRECT_ANSWER: [
                r"^hvad\s+(?:er|betyder|siger)\s+§",  # Direct paragraph lookup
                r"^definition\s+af",  # Simple definition
                r"^kan\s+du\s+(?:finde|fortælle)\s+om\s+§"  # Direct fact lookup
            ],
            AgentStrategy.DEEP_ANALYSIS: [
                r"(?:konsekvenser|implikationer|påvirkning)",
                r"(?:analyse|analyser|undersøg)",
                r"(?:kompleks|kompliceret|avanceret)",
                r"(?:sammenhæng|relation|forbindelse).*?mellem"
            ],
            AgentStrategy.MULTI_STEP_REASONING: [
                r"(?:forskellen|forskel).*?mellem.*?og",
                r"(?:sammenlign|kontra|versus)",
                r"(?:både|og|samt).*?(?:både|og|samt)",  # Multiple concepts
                r"(?:hvis|når).*?(?:så|da|derefter)"  # Conditional reasoning
            ],
            AgentStrategy.CLARIFICATION_DIALOGUE: [
                r"(?:det|dette|den|ham|hende|hans|hendes)\s",  # Pronoun references
                r"(?:også|ligeledes|tilsvarende)",  # Vague references
                r"(?:mere|yderligere).*?(?:information|detaljer)"  # Request for more info
            ],
            AgentStrategy.CROSS_DOMAIN_ANALYSIS: [
                r"(?:DBO|dobbeltbeskatning).*?(?:ligningsloven|kildeskatteloven)",
                r"(?:EU|europæisk).*?(?:dansk|national)",
                r"(?:international|udenlandsk).*?(?:skat|beskatning)",
                r"(?:grænsegænger|udlandslempelse).*?(?:§|paragraf)"
            ]
        }
    
    def _load_complexity_indicators(self) -> Dict[QueryComplexity, Dict[str, float]]:
        """Load indicators for query complexity assessment"""
        return {
            QueryComplexity.SIMPLE: {
                "single_paragraph_ref": 0.8,  # "§ 33A"
                "single_concept": 0.7,        # "skattepligt"
                "definition_request": 0.9     # "hvad er..."
            },
            QueryComplexity.MEDIUM: {
                "multiple_concepts": 0.6,     # "skattepligt og bopæl"
                "comparison_words": 0.7,      # "forskel mellem"
                "conditional_logic": 0.8      # "hvis... så..."
            },
            QueryComplexity.COMPLEX: {
                "multiple_paragraphs": 0.8,   # "§ 33A og § 16"
                "cross_law_refs": 0.9,        # "ligningsloven og kildeskatteloven"
                "legal_reasoning": 0.7        # "konsekvenser", "påvirkning"
            },
            QueryComplexity.MULTI_DOMAIN: {
                "international_refs": 0.9,   # "DBO", "EU-ret"
                "multiple_laws": 0.8,        # 3+ different laws mentioned
                "cross_border": 0.9          # "udland", "grænsegænger"
            }
        }
    
    def _load_domain_expansion_rules(self) -> Dict[str, List[str]]:
        """Load rules for suggesting domain expansions"""
        return {
            "international_tax": [
                "Skal jeg tjekke dobbeltbeskatningsoverenskomsten?",
                "Vil du vide om EU-direktiver der kan være relevante?",
                "Skal jeg undersøge særlige regler for grænsegængere?"
            ],
            "property_law": [
                "Skal jeg tjekke ejendomsavancebeskatning?",
                "Vil du vide om helårsbolig-reglerne?",
                "Skal jeg undersøge boligbeskatning?"
            ],
            "corporate_tax": [
                "Skal jeg tjekke selskabsbeskatning?",
                "Vil du vide om CFC-regler?",
                "Skal jeg undersøge transfer pricing?"
            ]
        }
    
    def generate_agent_guidance(
        self, 
        query: str, 
        search_results: List[SearchResult],
        session_id: str
    ) -> AgentGuidance:
        """
        Generate comprehensive agent guidance based on query, results, and conversation context
        """
        start_time = datetime.now()
        
        # Get or update conversation context
        context = self.memory_engine.update_context_with_query(session_id, query)
        
        # Analyze query complexity
        complexity = self._analyze_query_complexity(query, context)
        
        # Determine recommended strategy
        strategy = self._determine_agent_strategy(query, context, search_results, complexity)
        
        # Infer user intent
        intent = self.memory_engine.infer_user_intent(query, context)
        
        # Calculate confidence level
        confidence = self._calculate_guidance_confidence(query, context, search_results)
        
        # Get relevant past queries
        relevant_queries = self.memory_engine.get_relevant_past_queries(query, context)
        
        # Extract known entities
        known_entities = list(context.entities.keys())
        
        # Generate follow-up suggestions
        follow_ups = self._generate_follow_up_suggestions(query, context, search_results)
        
        # Generate domain expansion suggestions
        domain_suggestions = self._generate_domain_expansion_suggestions(query, context)
        
        # Generate clarification questions if needed
        clarifications = self._generate_clarification_questions(query, context, confidence)
        
        # Determine technical requirements
        requires_multi_hop = self._requires_multi_hop_reasoning(query, context, complexity)
        requires_cross_domain = self._requires_cross_domain_analysis(query, context)
        legal_hierarchy_needed = self._needs_legal_hierarchy_analysis(query, context)
        
        # Generate optimization hints
        optimization_hints = self._generate_optimization_hints(query, context, search_results)
        
        # Calculate expected result quality
        expected_quality = self._calculate_expected_result_quality(
            query, context, search_results, complexity
        )
        
        guidance = AgentGuidance(
            recommended_strategy=strategy,
            confidence_level=confidence,
            inferred_user_intent=intent,
            relevant_past_queries=relevant_queries,
            known_entities=known_entities,
            conversation_context=context,
            suggested_follow_ups=follow_ups,
            domain_expansion_suggestions=domain_suggestions,
            clarification_questions=clarifications,
            search_complexity=complexity,
            requires_multi_hop=requires_multi_hop,
            requires_cross_domain=requires_cross_domain,
            legal_hierarchy_needed=legal_hierarchy_needed,
            optimization_hints=optimization_hints,
            expected_result_quality=expected_quality
        )
        
        generation_time = (datetime.now() - start_time).total_seconds() * 1000
        
        if self.verbose:
            self.logger.info(
                f"Generated agent guidance in {generation_time:.1f}ms: "
                f"strategy={strategy.value}, confidence={confidence:.2f}, "
                f"complexity={complexity.value}"
            )
        
        return guidance
    
    def _analyze_query_complexity(self, query: str, context: ConversationContext) -> QueryComplexity:
        """Analyze query complexity based on linguistic patterns and context"""
        query_lower = query.lower()
        complexity_scores = {complexity: 0.0 for complexity in QueryComplexity}
        
        # Analyze linguistic patterns
        for complexity, indicators in self.complexity_indicators.items():
            for indicator, weight in indicators.items():
                if self._check_complexity_indicator(query_lower, indicator):
                    complexity_scores[complexity] += weight
        
        # Context-based complexity adjustment
        if len(context.legal_domains) > 1:
            complexity_scores[QueryComplexity.MULTI_DOMAIN] += 0.5
        
        if len(context.entities) > 2:
            complexity_scores[QueryComplexity.COMPLEX] += 0.3
        
        if len(context.query_history) > 3:
            complexity_scores[QueryComplexity.MEDIUM] += 0.2
        
        # Return highest scoring complexity
        return max(complexity_scores.items(), key=lambda x: x[1])[0]
    
    def _check_complexity_indicator(self, query_lower: str, indicator: str) -> bool:
        """Check if a specific complexity indicator is present in the query"""
        if indicator == "single_paragraph_ref":
            return bool(re.search(r'§\s*\d+[A-Z]?', query_lower)) and query_lower.count('§') == 1
        
        elif indicator == "single_concept":
            legal_concepts = ["skattepligt", "bopæl", "indkomst", "lempelse"]
            return sum(1 for concept in legal_concepts if concept in query_lower) == 1
        
        elif indicator == "definition_request":
            return bool(re.search(r'^hvad\s+(?:er|betyder)', query_lower))
        
        elif indicator == "multiple_concepts":
            legal_concepts = ["skattepligt", "bopæl", "indkomst", "lempelse", "beskatning"]
            return sum(1 for concept in legal_concepts if concept in query_lower) > 1
        
        elif indicator == "comparison_words":
            return bool(re.search(r'(?:forskel|forskellen|sammenlign|kontra)', query_lower))
        
        elif indicator == "conditional_logic":
            return bool(re.search(r'(?:hvis|når).*?(?:så|da)', query_lower))
        
        elif indicator == "multiple_paragraphs":
            return query_lower.count('§') > 1
        
        elif indicator == "cross_law_refs":
            laws = ["ligningsloven", "kildeskatteloven", "personskatteloven"]
            return sum(1 for law in laws if law in query_lower) > 1
        
        elif indicator == "legal_reasoning":
            return bool(re.search(r'(?:konsekvenser|påvirkning|implikationer|analyse)', query_lower))
        
        elif indicator == "international_refs":
            return bool(re.search(r'(?:DBO|dobbeltbeskatning|EU|international|udland)', query_lower))
        
        elif indicator == "multiple_laws":
            laws = ["lov", "bekendtgørelse", "direktiv", "overenskomst"]
            return sum(1 for law in laws if law in query_lower) >= 3
        
        elif indicator == "cross_border":
            return bool(re.search(r'(?:grænsegænger|udlandslempelse|kildestat|bopælsstat)', query_lower))
        
        return False
    
    def _determine_agent_strategy(
        self, 
        query: str, 
        context: ConversationContext,
        search_results: List[SearchResult],
        complexity: QueryComplexity
    ) -> AgentStrategy:
        """Determine the most appropriate agent strategy"""
        query_lower = query.lower()
        strategy_scores = {strategy: 0.0 for strategy in AgentStrategy}
        
        # Pattern-based strategy scoring
        for strategy, patterns in self.strategy_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    strategy_scores[strategy] += 1.0
        
        # Complexity-based strategy adjustment
        if complexity == QueryComplexity.SIMPLE:
            strategy_scores[AgentStrategy.DIRECT_ANSWER] += 1.0
        elif complexity == QueryComplexity.COMPLEX:
            strategy_scores[AgentStrategy.DEEP_ANALYSIS] += 1.0
        elif complexity == QueryComplexity.MULTI_DOMAIN:
            strategy_scores[AgentStrategy.CROSS_DOMAIN_ANALYSIS] += 1.0
        
        # Context-based strategy adjustment
        if len(context.entities) > 0 and any(pronoun in query_lower for pronoun in ["han", "hun", "hans", "hendes"]):
            strategy_scores[AgentStrategy.CLARIFICATION_DIALOGUE] += 0.5
        
        if len(search_results) < 3:
            strategy_scores[AgentStrategy.CLARIFICATION_DIALOGUE] += 0.3
        
        # Return highest scoring strategy
        return max(strategy_scores.items(), key=lambda x: x[1])[0]
    
    def _calculate_guidance_confidence(
        self, 
        query: str, 
        context: ConversationContext,
        search_results: List[SearchResult]
    ) -> float:
        """Calculate confidence level for the guidance"""
        confidence = 0.5  # Base confidence
        
        # Context confidence from memory engine
        context_confidence = self.memory_engine.calculate_context_confidence(context)
        confidence += context_confidence * 0.3
        
        # Search results quality
        if search_results:
            # Handle both SearchResult objects and dictionaries
            total_score = 0.0
            for r in search_results:
                if hasattr(r, 'score'):
                    total_score += r.score
                elif isinstance(r, dict) and 'score' in r:
                    total_score += r['score']
                elif isinstance(r, dict) and 'certainty' in r:
                    total_score += r['certainty']
                else:
                    total_score += 0.7  # Default score for items without score
            
            avg_score = total_score / len(search_results)
            confidence += avg_score * 0.3
        
        # Query clarity
        if not any(word in query.lower() for word in ["det", "dette", "han", "hun", "den"]):
            confidence += 0.2  # No ambiguous pronouns
        
        return min(confidence, 1.0)
    
    def _generate_follow_up_suggestions(
        self, 
        query: str, 
        context: ConversationContext,
        search_results: List[SearchResult]
    ) -> List[str]:
        """Generate intelligent follow-up suggestions"""
        suggestions = []
        
        # Use memory engine's suggestions
        memory_suggestions = self.memory_engine.suggest_follow_up_questions(query, context)
        suggestions.extend(memory_suggestions)
        
        # Result-based suggestions
        if search_results:
            for result in search_results[:2]:  # Top 2 results
                # Handle both SearchResult objects and dictionaries
                legal_domain = None
                if hasattr(result, 'legal_domain'):
                    legal_domain = result.legal_domain
                elif isinstance(result, dict) and 'legal_domain' in result:
                    legal_domain = result['legal_domain']
                elif isinstance(result, dict):
                    # Infer domain from content
                    content = f"{result.get('title', '')} {result.get('text', '')}".lower()
                    if any(term in content for term in ['international', 'dbo', 'grænsegænger']):
                        legal_domain = "international_tax"
                    elif any(term in content for term in ['skat', 'beskatning']):
                        legal_domain = "tax_law"
                
                if legal_domain == "international_tax":
                    suggestions.append("Skal jeg undersøge DBO-bestemmelser yderligere?")
                elif legal_domain == "tax_law":
                    suggestions.append("Vil du vide om relaterede skattebestemmelser?")
        
        return list(set(suggestions))[:3]  # Return unique suggestions, max 3
    
    def _generate_domain_expansion_suggestions(
        self, 
        query: str, 
        context: ConversationContext
    ) -> List[str]:
        """Generate suggestions for expanding to related legal domains"""
        suggestions = []
        query_lower = query.lower()
        
        # Check current domains and suggest expansions
        for domain in context.legal_domains:
            if domain in self.domain_expansion_rules:
                suggestions.extend(self.domain_expansion_rules[domain])
        
        # Query-based expansions
        if "skat" in query_lower and "international" not in query_lower:
            suggestions.append("Skal jeg tjekke internationale skatteaspekter?")
        
        if "ejendom" in query_lower and "avance" not in query_lower:
            suggestions.append("Skal jeg undersøge ejendomsavancebeskatning?")
        
        return list(set(suggestions))[:2]  # Return unique suggestions, max 2
    
    def _generate_clarification_questions(
        self, 
        query: str, 
        context: ConversationContext,
        confidence: float
    ) -> List[str]:
        """Generate clarification questions when confidence is low"""
        questions = []
        
        if confidence < 0.6:
            query_lower = query.lower()
            
            # Check for ambiguous pronouns
            if any(pronoun in query_lower for pronoun in ["han", "hun", "den", "det", "dette"]):
                questions.append("Kan du præcisere hvem eller hvad du refererer til?")
            
            # Check for vague references
            if "mere" in query_lower or "yderligere" in query_lower:
                questions.append("Hvad specifikt vil du vide mere om?")
            
            # Check for missing context
            if len(context.entities) == 0 and "skal" in query_lower:
                questions.append("Kan du give mere kontekst om situationen?")
        
        return questions[:2]  # Max 2 clarification questions
    
    def _requires_multi_hop_reasoning(
        self, 
        query: str, 
        context: ConversationContext,
        complexity: QueryComplexity
    ) -> bool:
        """Determine if multi-hop reasoning is required"""
        return (
            complexity in [QueryComplexity.COMPLEX, QueryComplexity.MULTI_DOMAIN] or
            len(context.legal_domains) > 1 or
            "sammenhæng" in query.lower() or
            "påvirkning" in query.lower()
        )
    
    def _requires_cross_domain_analysis(self, query: str, context: ConversationContext) -> bool:
        """Determine if cross-domain analysis is required"""
        return (
            len(context.legal_domains) > 1 or
            "DBO" in query or
            "dobbeltbeskatning" in query.lower() or
            "international" in query.lower()
        )
    
    def _needs_legal_hierarchy_analysis(self, query: str, context: ConversationContext) -> bool:
        """Determine if legal hierarchy analysis is needed"""
        return (
            "EU" in query or
            "direktiv" in query.lower() or
            ("DBO" in query and any("lov" in domain for domain in context.legal_domains)) or
            len(context.legal_domains) > 2
        )
    
    def _generate_optimization_hints(
        self, 
        query: str, 
        context: ConversationContext,
        search_results: List[SearchResult]
    ) -> Dict[str, str]:
        """Generate optimization hints for the agent"""
        hints = {}
        
        # Search optimization
        if len(search_results) < 3:
            hints["search_expansion"] = "Consider expanding search terms"
        
        # Context utilization
        if len(context.entities) > 0:
            hints["entity_focus"] = f"Focus on entities: {', '.join(list(context.entities.keys())[:3])}"
        
        # Domain-specific hints
        if "international_tax" in context.legal_domains:
            hints["hierarchy_check"] = "Check legal hierarchy: EU > DBO > National law"
        
        return hints
    
    def _calculate_expected_result_quality(
        self, 
        query: str, 
        context: ConversationContext,
        search_results: List[SearchResult],
        complexity: QueryComplexity
    ) -> float:
        """Calculate expected quality of the final result"""
        quality = 0.7  # Base quality
        
        # Search results quality
        if search_results:
            # Handle both SearchResult objects and dictionaries
            total_score = 0.0
            for r in search_results:
                if hasattr(r, 'score'):
                    total_score += r.score
                elif isinstance(r, dict) and 'score' in r:
                    total_score += r['score']
                elif isinstance(r, dict) and 'certainty' in r:
                    total_score += r['certainty']
                else:
                    total_score += 0.7  # Default score for items without score
            
            avg_score = total_score / len(search_results)
            quality += avg_score * 0.2
        
        # Context richness
        context_richness = min(len(context.entities) * 0.05 + len(context.query_history) * 0.02, 0.15)
        quality += context_richness
        
        # Complexity adjustment
        if complexity == QueryComplexity.SIMPLE:
            quality += 0.1  # Simple queries should have high quality
        elif complexity == QueryComplexity.MULTI_DOMAIN:
            quality -= 0.1  # Multi-domain queries are more challenging
        
        return min(quality, 1.0) 