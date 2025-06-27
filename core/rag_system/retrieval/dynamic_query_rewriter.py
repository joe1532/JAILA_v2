#!/usr/bin/env python3
"""
Phase 9 Step 1: Dynamic Query Rewriter
Real-time query optimization based on multi-domain feedback and AI-guided discovery
"""

import time
import logging
from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
import re
from datetime import datetime

# Import Phase 8 components
from .multi_domain_graph_retriever import MultiDomainGraphRetriever, MultiDomainSearchResult
from .advanced_path_traversal import AdvancedPathTraversal, ReasoningPath
from .predictive_entity_suggestion import PredictiveEntitySuggestion, SuggestionContext

# Import LLM components
from ..llm.model_interfaces import OpenAIInterface
from ..llm.llm_config import LLMConfig, LLMModel

logger = logging.getLogger(__name__)

class QueryRewriteStrategy(Enum):
    """Strategies for query rewriting"""
    ENTITY_EXPANSION = "entity_expansion"
    DOMAIN_BROADENING = "domain_broadening"
    RELATION_FOCUSING = "relation_focusing"
    CONFLICT_RESOLUTION = "conflict_resolution"
    SEMANTIC_ENHANCEMENT = "semantic_enhancement"
    CROSS_LAW_INTEGRATION = "cross_law_integration"

class QueryComplexity(Enum):
    """Query complexity levels"""
    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"
    MULTI_DOMAIN = "multi_domain"

@dataclass
class QueryAnalysis:
    """Analysis of original query"""
    original_query: str
    detected_entities: List[str]
    detected_domains: List[str]
    complexity: QueryComplexity
    legal_concepts: List[str]
    relation_types: List[str]
    confidence_score: float
    analysis_timestamp: datetime = field(default_factory=datetime.now)

@dataclass
class RewriteCandidate:
    """Candidate for query rewriting"""
    rewritten_query: str
    strategy: QueryRewriteStrategy
    confidence_score: float
    expected_improvement: float
    reasoning: str
    added_entities: List[str]
    added_concepts: List[str]
    estimated_results: int

@dataclass
class QueryRewriteResult:
    """Result of query rewriting process"""
    original_query: str
    best_rewrite: Optional[RewriteCandidate]
    all_candidates: List[RewriteCandidate]
    analysis: QueryAnalysis
    rewrite_time: float
    improvement_score: float
    fallback_used: bool

class DynamicQueryRewriter:
    """
    Phase 9 Step 1: Dynamic Query Rewriter
    
    Optimizes queries in real-time based on:
    - Multi-domain feedback from Phase 8 components
    - AI-guided entity discovery
    - Historical query performance
    - Cross-law relation patterns
    """
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        
        # Initialize Phase 8 components
        self.multi_domain_retriever = MultiDomainGraphRetriever(verbose=False)
        self.path_traversal = AdvancedPathTraversal(self.multi_domain_retriever, verbose=False)
        self.entity_suggestion = PredictiveEntitySuggestion(self.multi_domain_retriever, self.path_traversal, verbose=False)
        
        # Initialize LLM for query analysis
        self.llm_config = LLMConfig(
            model=LLMModel.GPT4O,
            temperature=0.3,  # Balanced creativity for rewriting
            max_tokens=1500
        )
        self.llm = OpenAIInterface(self.llm_config, self.llm_config.model)
        
        # Query performance tracking
        self.query_performance_history: Dict[str, List[float]] = {}
        self.rewrite_success_rate: Dict[QueryRewriteStrategy, float] = {}
        
        # Legal concept patterns
        self.legal_concept_patterns = {
            "skattepligt": ["skattepligtig", "skattepligt", "beskatning", "skat"],
            "udlandslempelse": ["udlandslempelse", "lempelse", "dobbeltbeskatning"],
            "udbytte": ["udbytte", "dividend", "aktieindkomst"],
            "kildeskat": ["kildeskat", "a-skat", "forskudsskat"],
            "transfer_pricing": ["transfer pricing", "armslængde", "koncernforbundne"]
        }
        
        if self.verbose:
            logger.info("🔄 Dynamic Query Rewriter initialized")
            logger.info(f"   📊 Legal concept patterns: {len(self.legal_concept_patterns)}")
    
    def rewrite_query(self, original_query: str, context: Dict[str, Any] = None) -> QueryRewriteResult:
        """
        Main method: Rewrite query for optimal performance
        
        Args:
            original_query: Original user query
            context: Additional context (previous results, user preferences, etc.)
            
        Returns:
            QueryRewriteResult with best rewrite and analysis
        """
        if self.verbose:
            logger.info(f"🔄 Starting dynamic query rewriting for: '{original_query}'")
        
        start_time = time.time()
        
        try:
            # Step 1: Analyze original query
            analysis = self._analyze_query(original_query, context)
            
            # Step 2: Generate rewrite candidates
            candidates = self._generate_rewrite_candidates(analysis, context)
            
            # Step 3: Evaluate and rank candidates
            ranked_candidates = self._evaluate_candidates(candidates, analysis)
            
            # Step 4: Select best rewrite
            best_rewrite = self._select_best_rewrite(ranked_candidates, analysis)
            
            # Step 5: Calculate improvement score
            improvement_score = self._calculate_improvement_score(best_rewrite, analysis)
            
            rewrite_time = time.time() - start_time
            
            result = QueryRewriteResult(
                original_query=original_query,
                best_rewrite=best_rewrite,
                all_candidates=ranked_candidates,
                analysis=analysis,
                rewrite_time=rewrite_time,
                improvement_score=improvement_score,
                fallback_used=best_rewrite is None
            )
            
            if self.verbose:
                logger.info(f"✅ Query rewriting completed in {rewrite_time:.3f}s")
                if best_rewrite:
                    logger.info(f"   🎯 Best rewrite: '{best_rewrite.rewritten_query}'")
                    logger.info(f"   📈 Expected improvement: {improvement_score:.2f}")
                else:
                    logger.info("   ⚠️ No beneficial rewrite found - using original query")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Query rewriting failed: {e}")
            return QueryRewriteResult(
                original_query=original_query,
                best_rewrite=None,
                all_candidates=[],
                analysis=QueryAnalysis(
                    original_query=original_query,
                    detected_entities=[],
                    detected_domains=[],
                    complexity=QueryComplexity.SIMPLE,
                    legal_concepts=[],
                    relation_types=[],
                    confidence_score=0.0
                ),
                rewrite_time=time.time() - start_time,
                improvement_score=0.0,
                fallback_used=True
            )
    
    def _analyze_query(self, query: str, context: Dict[str, Any] = None) -> QueryAnalysis:
        """Step 1: Analyze original query for rewriting opportunities"""
        if self.verbose:
            logger.info("   🔍 Analyzing original query...")
        
        # Detect entities (paragraphs, laws, etc.)
        detected_entities = self._extract_entities(query)
        
        # Detect legal domains
        detected_domains = self._detect_domains(query, detected_entities)
        
        # Assess complexity
        complexity = self._assess_complexity(query, detected_entities, detected_domains)
        
        # Extract legal concepts
        legal_concepts = self._extract_legal_concepts(query)
        
        # Detect relation types
        relation_types = self._detect_relation_types(query)
        
        # Calculate confidence score
        confidence_score = self._calculate_query_confidence(
            query, detected_entities, detected_domains, legal_concepts
        )
        
        analysis = QueryAnalysis(
            original_query=query,
            detected_entities=detected_entities,
            detected_domains=detected_domains,
            complexity=complexity,
            legal_concepts=legal_concepts,
            relation_types=relation_types,
            confidence_score=confidence_score
        )
        
        if self.verbose:
            logger.info(f"      Entities: {detected_entities}")
            logger.info(f"      Domains: {detected_domains}")
            logger.info(f"      Complexity: {complexity.value}")
            logger.info(f"      Confidence: {confidence_score:.2f}")
        
        return analysis
    
    def _extract_entities(self, query: str) -> List[str]:
        """Extract legal entities from query"""
        entities = []
        
        # Paragraph patterns
        paragraph_pattern = r'§\s*(\d+[A-Z]?(?:\s*stk\.\s*\d+)?)'
        paragraphs = re.findall(paragraph_pattern, query, re.IGNORECASE)
        entities.extend([f"§{p}" for p in paragraphs])
        
        # Law name patterns
        law_patterns = [
            r'ligningsloven?',
            r'kildeskatteloven?',
            r'personskatteloven?',
            r'selskabsskatteloven?'
        ]
        
        for pattern in law_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                entities.append(pattern.replace('?', '').replace('en', ''))
        
        return list(set(entities))
    
    def _detect_domains(self, query: str, entities: List[str]) -> List[str]:
        """Detect legal domains from query and entities"""
        domains = set()
        
        # Domain keywords
        domain_keywords = {
            "ligningsloven": ["ligning", "indkomst", "udlandslempelse", "transfer pricing"],
            "kildeskatteloven": ["kildeskat", "a-skat", "forskudsskat", "udbytter"],
            "personskatteloven": ["personskat", "topskat", "bundskat"],
            "selskabsskatteloven": ["selskabsskat", "selskab", "virksomhed"]
        }
        
        query_lower = query.lower()
        
        for domain, keywords in domain_keywords.items():
            if any(keyword in query_lower for keyword in keywords):
                domains.add(domain)
        
        # Add domains from entities
        for entity in entities:
            if "§" in entity:
                # Could be enhanced with entity-to-domain mapping
                if any(concept in query_lower for concept in ["udlandslempelse", "lempelse"]):
                    domains.add("ligningsloven")
                if any(concept in query_lower for concept in ["kildeskat", "udbytte"]):
                    domains.add("kildeskatteloven")
        
        return list(domains)
    
    def _assess_complexity(self, query: str, entities: List[str], domains: List[str]) -> QueryComplexity:
        """Assess query complexity"""
        complexity_score = 0
        
        # Entity count factor
        complexity_score += len(entities) * 0.3
        
        # Domain count factor
        complexity_score += len(domains) * 0.5
        
        # Query length factor
        word_count = len(query.split())
        if word_count > 15:
            complexity_score += 1.0
        elif word_count > 8:
            complexity_score += 0.5
        
        # Comparison keywords
        comparison_keywords = ["forskellen", "mellem", "kontra", "versus", "sammenlign"]
        if any(keyword in query.lower() for keyword in comparison_keywords):
            complexity_score += 1.0
        
        # Multi-hop indicators
        multihop_keywords = ["påvirker", "relateret", "sammenhæng", "koordinerer"]
        if any(keyword in query.lower() for keyword in multihop_keywords):
            complexity_score += 0.8
        
        # Determine complexity level
        if len(domains) > 1:
            return QueryComplexity.MULTI_DOMAIN
        elif complexity_score >= 2.0:
            return QueryComplexity.COMPLEX
        elif complexity_score >= 1.0:
            return QueryComplexity.MEDIUM
        else:
            return QueryComplexity.SIMPLE
    
    def _extract_legal_concepts(self, query: str) -> List[str]:
        """Extract legal concepts from query"""
        concepts = []
        query_lower = query.lower()
        
        for concept, patterns in self.legal_concept_patterns.items():
            if any(pattern in query_lower for pattern in patterns):
                concepts.append(concept)
        
        return concepts
    
    def _detect_relation_types(self, query: str) -> List[str]:
        """Detect relation types from query"""
        relation_indicators = {
            "COORDINATION": ["koordinerer", "arbejder sammen", "kombineret"],
            "REFERENCE": ["refererer", "henviser", "nævner"],
            "DEPENDENCY": ["afhænger", "kræver", "forudsætter"],
            "CONFLICT": ["konflikt", "modsiger", "uenighed"],
            "COMPLEMENT": ["supplerer", "komplementerer", "understøtter"]
        }
        
        detected_relations = []
        query_lower = query.lower()
        
        for relation_type, indicators in relation_indicators.items():
            if any(indicator in query_lower for indicator in indicators):
                detected_relations.append(relation_type)
        
        return detected_relations
    
    def _calculate_query_confidence(self, query: str, entities: List[str], 
                                  domains: List[str], concepts: List[str]) -> float:
        """Calculate confidence score for original query"""
        confidence = 0.0
        
        # Entity presence boosts confidence
        if entities:
            confidence += 0.3
        
        # Domain clarity boosts confidence
        if domains:
            confidence += 0.2
        
        # Legal concept presence boosts confidence
        if concepts:
            confidence += 0.2
        
        # Query specificity
        word_count = len(query.split())
        if 5 <= word_count <= 15:  # Optimal length
            confidence += 0.2
        elif word_count < 5:
            confidence += 0.1  # Too short
        
        # Completeness bonus
        if entities and domains and concepts:
            confidence += 0.1
        
        return min(confidence, 1.0)
    
    def _generate_rewrite_candidates(self, analysis: QueryAnalysis, 
                                   context: Dict[str, Any] = None) -> List[RewriteCandidate]:
        """Step 2: Generate rewrite candidates using different strategies"""
        if self.verbose:
            logger.info("   🎯 Generating rewrite candidates...")
        
        candidates = []
        
        # Strategy 1: Entity Expansion
        entity_candidates = self._generate_entity_expansion_candidates(analysis)
        candidates.extend(entity_candidates)
        
        # Strategy 2: Domain Broadening
        domain_candidates = self._generate_domain_broadening_candidates(analysis)
        candidates.extend(domain_candidates)
        
        # Strategy 3: Relation Focusing
        relation_candidates = self._generate_relation_focusing_candidates(analysis)
        candidates.extend(relation_candidates)
        
        # Strategy 4: Cross-Law Integration
        cross_law_candidates = self._generate_cross_law_integration_candidates(analysis)
        candidates.extend(cross_law_candidates)
        
        # Strategy 5: Semantic Enhancement
        semantic_candidates = self._generate_semantic_enhancement_candidates(analysis)
        candidates.extend(semantic_candidates)
        
        if self.verbose:
            logger.info(f"      Generated {len(candidates)} rewrite candidates")
        
        return candidates
    
    def _generate_entity_expansion_candidates(self, analysis: QueryAnalysis) -> List[RewriteCandidate]:
        """Generate candidates by expanding entities"""
        candidates = []
        
        if not analysis.detected_entities:
            return candidates
        
        try:
            # Use predictive entity suggestion to find related entities
            for entity in analysis.detected_entities:
                suggestion_context = SuggestionContext(
                    current_query=f"Query about {entity}",
                    current_entities=[entity],
                    analysis_goal="entity_expansion",
                    domain_focus=None,
                    complexity_level="medium",
                    user_expertise="intermediate"
                )
                suggestions_result = self.entity_suggestion.suggest_entities(suggestion_context)
                
                if suggestions_result.suggestions:
                    # Create expanded query
                    additional_entities = [s.entity_id for s in suggestions_result.suggestions[:2]]
                    expanded_query = f"{analysis.original_query} (inkludér også {', '.join(additional_entities)})"
                    
                    candidate = RewriteCandidate(
                        rewritten_query=expanded_query,
                        strategy=QueryRewriteStrategy.ENTITY_EXPANSION,
                        confidence_score=0.7,
                        expected_improvement=0.3,
                        reasoning=f"Expanded with related entities: {', '.join(additional_entities)}",
                        added_entities=additional_entities,
                        added_concepts=[],
                        estimated_results=len(additional_entities) * 2
                    )
                    candidates.append(candidate)
        
        except Exception as e:
            logger.warning(f"Entity expansion failed: {e}")
        
        return candidates
    
    def _generate_domain_broadening_candidates(self, analysis: QueryAnalysis) -> List[RewriteCandidate]:
        """Generate candidates by broadening domain scope"""
        candidates = []
        
        if len(analysis.detected_domains) >= 2:
            return candidates  # Already multi-domain
        
        # Suggest cross-domain expansion
        domain_expansions = {
            "ligningsloven": "kildeskatteloven",
            "kildeskatteloven": "ligningsloven"
        }
        
        for current_domain in analysis.detected_domains:
            if current_domain in domain_expansions:
                target_domain = domain_expansions[current_domain]
                
                broadened_query = f"{analysis.original_query} (inkludér også {target_domain})"
                
                candidate = RewriteCandidate(
                    rewritten_query=broadened_query,
                    strategy=QueryRewriteStrategy.DOMAIN_BROADENING,
                    confidence_score=0.6,
                    expected_improvement=0.4,
                    reasoning=f"Broadened scope to include {target_domain}",
                    added_entities=[],
                    added_concepts=[target_domain],
                    estimated_results=5
                )
                candidates.append(candidate)
        
        return candidates
    
    def _generate_relation_focusing_candidates(self, analysis: QueryAnalysis) -> List[RewriteCandidate]:
        """Generate candidates by focusing on specific relations"""
        candidates = []
        
        if not analysis.detected_entities or len(analysis.detected_entities) < 2:
            return candidates
        
        # Focus on specific relation types
        relation_focuses = [
            ("koordination", "Hvordan koordinerer"),
            ("sammenhæng", "Hvad er sammenhængen mellem"),
            ("påvirkning", "Hvordan påvirker")
        ]
        
        for relation_type, prefix in relation_focuses:
            entities_str = " og ".join(analysis.detected_entities)
            focused_query = f"{prefix} {entities_str}?"
            
            candidate = RewriteCandidate(
                rewritten_query=focused_query,
                strategy=QueryRewriteStrategy.RELATION_FOCUSING,
                confidence_score=0.8,
                expected_improvement=0.2,
                reasoning=f"Focused on {relation_type} between entities",
                added_entities=[],
                added_concepts=[relation_type],
                estimated_results=3
            )
            candidates.append(candidate)
        
        return candidates
    
    def _generate_cross_law_integration_candidates(self, analysis: QueryAnalysis) -> List[RewriteCandidate]:
        """Generate candidates with cross-law integration"""
        candidates = []
        
        if analysis.complexity != QueryComplexity.MULTI_DOMAIN:
            # Try to make it multi-domain
            cross_law_patterns = {
                "udlandslempelse": "skattepligt i kildeskatteloven",
                "udbytte": "kildeskat på udbytter",
                "transfer_pricing": "koordination mellem love"
            }
            
            for concept in analysis.legal_concepts:
                if concept in cross_law_patterns:
                    cross_law_addition = cross_law_patterns[concept]
                    integrated_query = f"{analysis.original_query} og {cross_law_addition}"
                    
                    candidate = RewriteCandidate(
                        rewritten_query=integrated_query,
                        strategy=QueryRewriteStrategy.CROSS_LAW_INTEGRATION,
                        confidence_score=0.9,
                        expected_improvement=0.5,
                        reasoning=f"Integrated cross-law perspective: {cross_law_addition}",
                        added_entities=[],
                        added_concepts=[cross_law_addition],
                        estimated_results=4
                    )
                    candidates.append(candidate)
        
        return candidates
    
    def _generate_semantic_enhancement_candidates(self, analysis: QueryAnalysis) -> List[RewriteCandidate]:
        """Generate candidates with semantic enhancement"""
        candidates = []
        
        # Add legal context and precision
        if analysis.confidence_score < 0.6:
            # Query needs semantic enhancement
            enhanced_query = f"I dansk skattelovgivning: {analysis.original_query}"
            
            if analysis.detected_domains:
                domain_context = " og ".join(analysis.detected_domains)
                enhanced_query += f" (fokus på {domain_context})"
            
            candidate = RewriteCandidate(
                rewritten_query=enhanced_query,
                strategy=QueryRewriteStrategy.SEMANTIC_ENHANCEMENT,
                confidence_score=0.7,
                expected_improvement=0.3,
                reasoning="Added legal context and domain focus",
                added_entities=[],
                added_concepts=["legal context"],
                estimated_results=3
            )
            candidates.append(candidate)
        
        return candidates
    
    def _evaluate_candidates(self, candidates: List[RewriteCandidate], 
                           analysis: QueryAnalysis) -> List[RewriteCandidate]:
        """Step 3: Evaluate and rank candidates"""
        if self.verbose:
            logger.info("   📊 Evaluating rewrite candidates...")
        
        for candidate in candidates:
            # Calculate composite score
            score = (
                candidate.confidence_score * 0.4 +
                candidate.expected_improvement * 0.3 +
                self._calculate_strategy_success_rate(candidate.strategy) * 0.2 +
                self._calculate_complexity_match(candidate, analysis) * 0.1
            )
            candidate.confidence_score = score
        
        # Sort by confidence score
        ranked_candidates = sorted(candidates, key=lambda c: c.confidence_score, reverse=True)
        
        if self.verbose:
            for i, candidate in enumerate(ranked_candidates[:3], 1):
                logger.info(f"      {i}. {candidate.strategy.value}: {candidate.confidence_score:.2f}")
        
        return ranked_candidates
    
    def _calculate_strategy_success_rate(self, strategy: QueryRewriteStrategy) -> float:
        """Calculate historical success rate for strategy"""
        return self.rewrite_success_rate.get(strategy, 0.5)  # Default 50%
    
    def _calculate_complexity_match(self, candidate: RewriteCandidate, analysis: QueryAnalysis) -> float:
        """Calculate how well candidate matches query complexity"""
        # Simple heuristic based on strategy appropriateness
        complexity_strategy_match = {
            QueryComplexity.SIMPLE: [QueryRewriteStrategy.SEMANTIC_ENHANCEMENT],
            QueryComplexity.MEDIUM: [QueryRewriteStrategy.ENTITY_EXPANSION, QueryRewriteStrategy.RELATION_FOCUSING],
            QueryComplexity.COMPLEX: [QueryRewriteStrategy.DOMAIN_BROADENING, QueryRewriteStrategy.CROSS_LAW_INTEGRATION],
            QueryComplexity.MULTI_DOMAIN: [QueryRewriteStrategy.CROSS_LAW_INTEGRATION, QueryRewriteStrategy.RELATION_FOCUSING]
        }
        
        appropriate_strategies = complexity_strategy_match.get(analysis.complexity, [])
        return 1.0 if candidate.strategy in appropriate_strategies else 0.5
    
    def _select_best_rewrite(self, candidates: List[RewriteCandidate], 
                           analysis: QueryAnalysis) -> Optional[RewriteCandidate]:
        """Step 4: Select best rewrite candidate"""
        if not candidates:
            return None
        
        best_candidate = candidates[0]
        
        # Only use rewrite if it's significantly better
        improvement_threshold = 0.6
        if best_candidate.confidence_score >= improvement_threshold:
            return best_candidate
        
        return None  # Use original query
    
    def _calculate_improvement_score(self, best_rewrite: Optional[RewriteCandidate], 
                                   analysis: QueryAnalysis) -> float:
        """Step 5: Calculate expected improvement score"""
        if not best_rewrite:
            return 0.0
        
        return best_rewrite.expected_improvement
    
    def update_performance_history(self, query: str, rewrite_result: QueryRewriteResult, 
                                 actual_performance: float):
        """Update query performance history for learning"""
        if query not in self.query_performance_history:
            self.query_performance_history[query] = []
        
        self.query_performance_history[query].append(actual_performance)
        
        # Update strategy success rates
        if rewrite_result.best_rewrite:
            strategy = rewrite_result.best_rewrite.strategy
            if strategy not in self.rewrite_success_rate:
                self.rewrite_success_rate[strategy] = 0.5
            
            # Simple learning: adjust success rate based on performance
            current_rate = self.rewrite_success_rate[strategy]
            learning_rate = 0.1
            self.rewrite_success_rate[strategy] = (
                current_rate * (1 - learning_rate) + actual_performance * learning_rate
            )
    
    def get_rewriter_stats(self) -> Dict[str, Any]:
        """Get rewriter statistics"""
        return {
            "total_queries_processed": len(self.query_performance_history),
            "strategy_success_rates": dict(self.rewrite_success_rate),
            "average_performance": sum(
                sum(performances) / len(performances) 
                for performances in self.query_performance_history.values()
            ) / len(self.query_performance_history) if self.query_performance_history else 0.0
        }