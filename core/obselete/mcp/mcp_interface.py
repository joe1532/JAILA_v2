"""
MCP Interface - Phase 1: Bidirectional Memory
Main interface for Model Context Protocol with intelligent agent guidance
"""

import time
import uuid
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime

from .mcp_data_models import (
    MCPGuidedResult, AgentGuidance, SearchResult, 
    MCPPerformanceMetrics, ConversationContext
)
from .conversation_memory import ConversationMemoryEngine
from .agent_guidance import MCPAgentGuidanceGenerator
from .cross_source_reasoning import CrossSourceReasoningEngine
from .feedback_engine import MCPFeedbackEngine
from .adaptive_optimizer import AdaptiveMCPQueryOptimizer

# Import existing RAG components
from core.rag_system.simple_rag import SimpleRAG, RAGConfig

class MCPInterface:
    """
    Main MCP Interface - All Phases: Bidirectional Memory + Cross-source Reasoning + Feedback Loop
    
    Provides intelligent context-aware search with:
    - Phase 1: Agent guidance generation and conversation memory
    - Phase 2: Cross-source legal hierarchy analysis and subsumption reasoning
    - Phase 3: Adaptive optimization and intelligent feedback learning
    
    This is the complete next-generation MCP system that learns and improves over time.
    """
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.logger = logging.getLogger(__name__)
        
        # Initialize core components
        self.memory_engine = ConversationMemoryEngine(verbose=verbose)
        self.guidance_generator = MCPAgentGuidanceGenerator(
            self.memory_engine, verbose=verbose
        )
        
        # Phase 2: Cross-source Reasoning Engine
        self.cross_source_engine = CrossSourceReasoningEngine(verbose=verbose)
        
        # Phase 3: Feedback and Adaptive Optimization
        self.feedback_engine = MCPFeedbackEngine(max_history_size=10000)
        self.adaptive_optimizer = AdaptiveMCPQueryOptimizer(self.feedback_engine)
        
        # Initialize RAG system for search
        self.rag_config = RAGConfig(
            verbose=False,
            max_documents=5,
            search_type="auto",
            temperature=0.1,
            max_tokens=1200
        )
        self.rag_system = SimpleRAG(self.rag_config)
        
        # Performance tracking
        self.performance_metrics: List[MCPPerformanceMetrics] = []
        
        if self.verbose:
            self.logger.info("MCP Interface initialized - All Phases: Bidirectional Memory + Cross-source Reasoning + Feedback Loop")
    
    def enhanced_search_with_guidance(
        self, 
        query: str, 
        session_id: Optional[str] = None,
        limit: int = 5
    ) -> MCPGuidedResult:
        """
        Enhanced MCP search that returns both search results AND agent guidance
        
        This is the core bidirectional functionality where MCP provides:
        1. Traditional search results
        2. Strategic guidance for the agent's next actions
        """
        start_time = time.time()
        
        # Generate session ID if not provided
        if session_id is None:
            session_id = str(uuid.uuid4())[:8]
        
        if self.verbose:
            self.logger.info(f"MCP enhanced search: '{query}' (session: {session_id})")
        
        # Step 1: Perform contextual search
        search_start = time.time()
        search_results = self._perform_contextual_search(query, session_id, limit)
        search_time = (time.time() - search_start) * 1000
        
        # Step 2: Generate agent guidance (THE REVOLUTIONARY PART)
        guidance_start = time.time()
        agent_guidance = self.guidance_generator.generate_agent_guidance(
            query, search_results, session_id
        )
        guidance_time = (time.time() - guidance_start) * 1000
        
        # Step 3: Create guided result
        total_time = (time.time() - start_time) * 1000
        
        guided_result = MCPGuidedResult(
            search_results=search_results,
            query=query,
            agent_guidance=agent_guidance,
            conversation_context=agent_guidance.conversation_context,
            search_time_ms=search_time,
            guidance_generation_time_ms=guidance_time,
            total_time_ms=total_time
        )
        
        # Step 4: Track performance
        self._track_performance(query, guided_result)
        
        if self.verbose:
            self.logger.info(
                f"MCP guided result: {len(search_results)} results, "
                f"strategy={agent_guidance.recommended_strategy.value}, "
                f"confidence={agent_guidance.confidence_level:.2f}, "
                f"time={total_time:.1f}ms"
            )
        
        return guided_result
    
    def enhanced_search_with_legal_hierarchy(
        self, 
        query: str, 
        search_results: List[Dict[str, Any]], 
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Enhanced search combining MCP guidance with Danish legal hierarchy analysis
        
        Følger dansk juridisk metode:
        1. Dimensionsanalyse (National vs International)
        2. National ret klarlægning (Lov → Retspraksis → DJV)
        3. International koordination (hvis relevant)
        4. MCP guidance integration
        """
        
        try:
            start_time = time.time()
            
            if self.verbose:
                print(f"🏛️ Enhanced search with Danish legal hierarchy: {query}")
            
            # Phase 1: Generate MCP guidance
            guidance_start = time.time()
            # Generate a session_id for this analysis if context provided
            session_id = context.get('session_id', 'danish_legal_analysis') if context else 'danish_legal_analysis'
            mcp_guidance = self.guidance_generator.generate_agent_guidance(query, search_results, session_id)
            guidance_time = time.time() - guidance_start
            
            # Phase 2: Perform Danish legal hierarchy analysis
            hierarchy_start = time.time()
            
            # Prepare query context for cross-source analysis
            query_context = {
                'query': query,
                'entities': context.get('entities', []) if context else [],
                'user_intent': context.get('intent', 'unknown') if context else 'unknown',
                'conversation_history': self.conversation_history[-3:] if self.conversation_history else []
            }
            
            # Perform cross-source reasoning with Danish methodology
            legal_analysis = self.cross_source_engine.analyze_cross_source_hierarchy(
                search_results, query_context
            )
            
            hierarchy_time = time.time() - hierarchy_start
            total_time = time.time() - start_time
            
            # Combine MCP guidance with legal hierarchy insights
            enhanced_recommendations = self._combine_mcp_with_legal_hierarchy(
                mcp_guidance, legal_analysis
            )
            
            # Build comprehensive result
            result = {
                # Original MCP results
                'search_results': search_results,
                'agent_guidance': mcp_guidance,
                
                # Danish legal hierarchy analysis
                'legal_hierarchy_analysis': {
                    'case_dimension': {
                        'scope': legal_analysis.case_dimension.scope.value,
                        'primary_jurisdiction': legal_analysis.case_dimension.primary_jurisdiction,
                        'secondary_jurisdictions': legal_analysis.case_dimension.secondary_jurisdictions,
                        'international_indicators': legal_analysis.case_dimension.international_indicators
                    },
                    'national_analysis': {
                        'primary_statutory_authority': legal_analysis.national_analysis.primary_statutory_authority.title if legal_analysis.national_analysis.primary_statutory_authority else None,
                        'interpretive_case_law': [source.title for source in legal_analysis.national_analysis.interpretive_case_law],
                        'djv_validation': {
                            'status': legal_analysis.national_analysis.djv_validation.status.value if legal_analysis.national_analysis.djv_validation else 'not_available',
                            'confidence': legal_analysis.national_analysis.djv_validation.confidence if legal_analysis.national_analysis.djv_validation else 0.0,
                            'investigation_required': legal_analysis.national_analysis.djv_validation.investigation_required if legal_analysis.national_analysis.djv_validation else False
                        },
                        'legal_conclusion': legal_analysis.national_analysis.legal_conclusion,
                        'confidence_score': legal_analysis.national_analysis.confidence_score
                    },
                    'treaty_coordination': legal_analysis.treaty_coordination.title if legal_analysis.treaty_coordination else None,
                    'conflicts_identified': [
                        {
                            'type': conflict.conflict_type,
                            'description': conflict.description,
                            'resolution': conflict.resolution,
                            'rationale': conflict.resolution_rationale
                        }
                        for conflict in legal_analysis.conflicts_identified
                    ],
                    'subsumption_chain': {
                        'primary_conclusion': legal_analysis.subsumption_chain.primary_conclusion if legal_analysis.subsumption_chain else None,
                        'reasoning_path': legal_analysis.subsumption_chain.reasoning_path if legal_analysis.subsumption_chain else [],
                        'overall_confidence': legal_analysis.subsumption_chain.overall_confidence if legal_analysis.subsumption_chain else 0.0,
                        'links_count': len(legal_analysis.subsumption_chain.links) if legal_analysis.subsumption_chain else 0
                    },
                    'resolution_rationale': legal_analysis.resolution_rationale,
                    'confidence_score': legal_analysis.confidence_score,
                    'applicable_domains': [domain.value for domain in legal_analysis.applicable_domains],
                    'cross_references': legal_analysis.cross_references
                },
                
                # Enhanced recommendations combining both phases
                'enhanced_recommendations': enhanced_recommendations,
                
                # Performance metrics
                'performance': {
                    'mcp_guidance_time': guidance_time,
                    'legal_hierarchy_time': hierarchy_time,
                    'total_time': total_time,
                    'phases_completed': 2
                },
                
                # Quality indicators
                'quality_indicators': {
                    'mcp_confidence': mcp_guidance.get('confidence', 0.0),
                    'legal_confidence': legal_analysis.confidence_score,
                    'combined_confidence': (mcp_guidance.get('confidence', 0.0) + legal_analysis.confidence_score) / 2,
                    'has_statutory_authority': legal_analysis.national_analysis.primary_statutory_authority is not None,
                    'has_case_law_interpretation': len(legal_analysis.national_analysis.interpretive_case_law) > 0,
                    'djv_status': legal_analysis.national_analysis.djv_validation.status.value if legal_analysis.national_analysis.djv_validation else 'unknown',
                    'international_coordination': legal_analysis.treaty_coordination is not None
                }
            }
            
            # Store in conversation history
            self._update_conversation_history(query, result, 'enhanced_legal_hierarchy')
            
            if self.verbose:
                print(f"✅ Enhanced search completed in {total_time:.3f}s")
                print(f"   📊 Legal confidence: {legal_analysis.confidence_score:.2f}")
                print(f"   🏛️ Primary authority: {legal_analysis.national_analysis.primary_statutory_authority.title if legal_analysis.national_analysis.primary_statutory_authority else 'None'}")
                if legal_analysis.national_analysis.djv_validation:
                    print(f"   📋 DJV status: {legal_analysis.national_analysis.djv_validation.status.value}")
            
            return result
            
        except Exception as e:
            if self.verbose:
                print(f"❌ Enhanced search error: {e}")
            
            # Fallback to basic MCP guidance
            return {
                'search_results': search_results,
                'agent_guidance': self.guidance_generator.generate_agent_guidance(query, search_results, session_id),
                'legal_hierarchy_analysis': None,
                'enhanced_recommendations': ['Fallback til basic MCP guidance'],
                'error': str(e),
                'performance': {'total_time': 0, 'phases_completed': 1}
            }
    
    def _combine_mcp_with_legal_hierarchy(
        self, 
        mcp_guidance: Dict[str, Any], 
        legal_analysis
    ) -> List[str]:
        """Combine MCP guidance with Danish legal hierarchy insights"""
        
        recommendations = []
        
        # Add MCP strategic recommendations
        if mcp_guidance.get('recommendations'):
            recommendations.extend(mcp_guidance['recommendations'][:2])  # Top 2 MCP recommendations
        
        # Add legal hierarchy specific recommendations
        if legal_analysis.national_analysis.primary_statutory_authority:
            recommendations.append(
                f"📖 Primær hjemmel: {legal_analysis.national_analysis.primary_statutory_authority.title}"
            )
        
        # Case law recommendations
        if legal_analysis.national_analysis.interpretive_case_law:
            recommendations.append(
                f"⚖️ Retspraksis: {len(legal_analysis.national_analysis.interpretive_case_law)} relevante afgørelser fundet"
            )
        
        # DJV validation recommendations
        if legal_analysis.national_analysis.djv_validation:
            djv_status = legal_analysis.national_analysis.djv_validation.status.value
            if djv_status == 'agrees':
                recommendations.append("✅ DJV støtter den juridiske konklusion")
            elif djv_status == 'disagrees':
                recommendations.append("⚠️ DJV konflikt - kræver yderligere undersøgelse")
            else:
                recommendations.append("📋 DJV omtaler ikke dette emne direkte")
        
        # International coordination
        if legal_analysis.treaty_coordination:
            recommendations.append(
                f"🌍 International koordination: {legal_analysis.treaty_coordination.title}"
            )
        
        # Cross-references
        if legal_analysis.cross_references:
            recommendations.append(f"🔗 {len(legal_analysis.cross_references)} relevante krydshenvinsinger identificeret")
        
        # Quality assessment
        if legal_analysis.confidence_score > 0.8:
            recommendations.append("🎯 Høj juridisk kvalitet - robust grundlag for beslutning")
        elif legal_analysis.confidence_score > 0.6:
            recommendations.append("📊 God juridisk kvalitet - acceptabelt grundlag")
        else:
            recommendations.append("⚠️ Lav juridisk kvalitet - overvej yderligere research")
        
        return recommendations[:8]  # Max 8 combined recommendations
    
    def _perform_contextual_search(
        self, 
        query: str, 
        session_id: str, 
        limit: int
    ) -> List[SearchResult]:
        """
        Perform contextual search using conversation memory for query enrichment
        """
        # Get conversation context
        context = self.memory_engine.get_or_create_context(session_id)
        
        # Enrich query with context
        enriched_query = self._enrich_query_with_context(query, context)
        
        if self.verbose and enriched_query != query:
            self.logger.info(f"Query enriched: '{query}' -> '{enriched_query}'")
        
        # Perform RAG search
        try:
            rag_response = self.rag_system.ask(enriched_query)
            
            # Debug: Check response structure
            if self.verbose:
                self.logger.info(f"RAG response type: {type(rag_response)}")
                self.logger.info(f"RAG response attributes: {dir(rag_response)}")
                if hasattr(rag_response, 'sources'):
                    self.logger.info(f"Sources type: {type(rag_response.sources)}")
            
            # Convert RAG sources to SearchResult format
            search_results = []
            
            # Handle different response formats
            sources = []
            if hasattr(rag_response, 'sources') and rag_response.sources:
                if isinstance(rag_response.sources, list):
                    sources = rag_response.sources
                elif isinstance(rag_response.sources, bool):
                    # If sources is boolean, create a dummy result from the response text
                    if hasattr(rag_response, 'response'):
                        sources = [{
                            'text': rag_response.response[:500],
                            'title': 'RAG Response',
                            'certainty': 0.7,
                            'chunk_id': 'rag_response'
                        }]
            elif hasattr(rag_response, 'response'):
                # Fallback: create result from response text
                sources = [{
                    'text': rag_response.response[:500],
                    'title': 'RAG Response',
                    'certainty': 0.7,
                    'chunk_id': 'rag_response'
                }]
            
            for source in sources:
                search_result = SearchResult(
                    content=source.get('text', ''),
                    source=source.get('title', 'Unknown'),
                    score=source.get('certainty', 0.5),
                    chunk_id=source.get('chunk_id', 'unknown'),
                    metadata=source,
                    legal_domain=self._infer_legal_domain(source),
                    relevance_explanation=f"Relevant to: {query}"
                )
                search_results.append(search_result)
            
            return search_results[:limit]
            
        except Exception as e:
            self.logger.error(f"Search error in MCP: {e}")
            return []
    
    def _enrich_query_with_context(self, query: str, context: ConversationContext) -> str:
        """
        Enrich query with conversation context for better search results
        """
        enriched_parts = [query]
        
        # Add entity context
        if context.entities:
            # Add person context
            persons = [name for name, entity in context.entities.items() 
                      if entity.entity_type == "person"]
            if persons and not any(person.lower() in query.lower() for person in persons):
                enriched_parts.append(f"(person: {persons[0]})")
            
            # Add location context
            locations = [name for name, entity in context.entities.items() 
                        if entity.entity_type == "location" and name != "Danmark"]
            if locations and not any(loc.lower() in query.lower() for loc in locations):
                enriched_parts.append(f"(location: {locations[0]})")
        
        # Add legal domain context
        if context.legal_domains:
            primary_domain = context.legal_domains[0]
            if primary_domain == "international_tax" and "international" not in query.lower():
                enriched_parts.append("(international tax)")
        
        # Add case facts context
        if context.inferred_case_facts:
            # Add most relevant case fact if not already in query
            for fact in context.inferred_case_facts[:1]:  # Just the first one
                if not any(word in query.lower() for word in fact.lower().split()[:3]):
                    enriched_parts.append(f"({fact})")
        
        enriched_query = " ".join(enriched_parts)
        
        # Limit total query length
        if len(enriched_query) > 200:
            enriched_query = enriched_query[:200] + "..."
        
        return enriched_query
    
    def _infer_legal_domain(self, source: Dict[str, Any]) -> Optional[str]:
        """Infer legal domain from search result source"""
        title = source.get('title', '').lower()
        text = source.get('text', '').lower()
        
        if any(term in title or term in text for term in ['dbo', 'dobbeltbeskatning', 'international']):
            return "international_tax"
        elif any(term in title or term in text for term in ['ejendom', 'bolig', 'avance']):
            return "property_law"
        elif any(term in title or term in text for term in ['skat', 'beskatning', 'indkomst']):
            return "tax_law"
        else:
            return "general_law"
    
    def _track_performance(self, query: str, result: MCPGuidedResult) -> None:
        """Track performance metrics for continuous improvement"""
        query_id = str(uuid.uuid4())[:8]
        
        # Calculate guidance accuracy (simplified for Phase 1)
        guidance_accuracy = min(result.agent_guidance.confidence_level + 0.1, 1.0)
        
        # Calculate result quality
        result_quality = 0.8  # Default, will be improved with user feedback
        if result.search_results:
            avg_score = sum(r.score for r in result.search_results) / len(result.search_results)
            result_quality = avg_score
        
        metrics = MCPPerformanceMetrics(
            query_id=query_id,
            query=query,
            guidance_accuracy=guidance_accuracy,
            result_quality=result_quality,
            execution_time_ms=result.total_time_ms,
            strategy_effectiveness=result.agent_guidance.expected_result_quality
        )
        
        self.performance_metrics.append(metrics)
        
        # Keep only last 100 metrics
        if len(self.performance_metrics) > 100:
            self.performance_metrics = self.performance_metrics[-100:]
    
    def get_conversation_context(self, session_id: str) -> Optional[ConversationContext]:
        """Get conversation context for a session"""
        return self.memory_engine.active_contexts.get(session_id)
    
    def save_conversation_context(self, session_id: str) -> None:
        """Save conversation context to persistent storage"""
        self.memory_engine.save_context(session_id)
    
    def load_conversation_context(self, session_id: str) -> Optional[ConversationContext]:
        """Load conversation context from persistent storage"""
        return self.memory_engine.load_context(session_id)
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary for monitoring and optimization"""
        if not self.performance_metrics:
            return {"status": "no_data"}
        
        recent_metrics = self.performance_metrics[-20:]  # Last 20 queries
        
        avg_guidance_accuracy = sum(m.guidance_accuracy for m in recent_metrics) / len(recent_metrics)
        avg_result_quality = sum(m.result_quality for m in recent_metrics) / len(recent_metrics)
        avg_execution_time = sum(m.execution_time_ms for m in recent_metrics) / len(recent_metrics)
        avg_strategy_effectiveness = sum(m.strategy_effectiveness for m in recent_metrics) / len(recent_metrics)
        
        return {
            "status": "active",
            "total_queries": len(self.performance_metrics),
            "recent_performance": {
                "guidance_accuracy": avg_guidance_accuracy,
                "result_quality": avg_result_quality,
                "execution_time_ms": avg_execution_time,
                "strategy_effectiveness": avg_strategy_effectiveness
            },
            "active_sessions": len(self.memory_engine.active_contexts),
            "phase": "Phase 1: Bidirectional Memory"
        }
    
    async def intelligent_adaptive_search(
        self, 
        query: str, 
        session_id: Optional[str] = None,
        limit: int = 5,
        user_feedback: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Phase 3: Complete Intelligent Adaptive Search with Feedback Learning
        
        This method represents the culmination of all three phases:
        1. Bidirectional Memory: Agent guidance and conversation context
        2. Cross-source Reasoning: Legal hierarchy and subsumption analysis  
        3. Feedback Loop: Adaptive optimization and continuous learning
        
        The system learns from each query and continuously improves its performance.
        """
        start_time = time.time()
        
        # Generate session ID if not provided
        if session_id is None:
            session_id = str(uuid.uuid4())[:8]
        
        if self.verbose:
            self.logger.info(f"MCP Phase 3 intelligent adaptive search: '{query}' (session: {session_id})")
        
        # Step 1: Get optimization recommendation from adaptive optimizer
        optimization_start = time.time()
        
        # Prepare context for optimization
        context = self.memory_engine.get_or_create_context(session_id)
        optimization_context = {
            'entities': [{'name': name, 'type': entity.entity_type} 
                        for name, entity in context.entities.items()] if context.entities else [],
            'legal_domains': context.legal_domains or [],
            'case_facts': context.inferred_case_facts or []
        }
        
        # Get optimized search strategy
        optimized_strategy = await self.adaptive_optimizer.optimize_query_strategy(
            query, optimization_context, user_feedback
        )
        
        optimization_time = (time.time() - optimization_start) * 1000
        
        # Step 2: Execute search using optimized strategy
        search_start = time.time()
        
        if optimized_strategy.include_cross_source and optimized_strategy.enable_hierarchy_analysis:
            # Use full Phase 2 search with legal hierarchy
            search_result = self.enhanced_search_with_legal_hierarchy(query, session_id, limit)
            search_type = "cross_source_hierarchy"
        elif optimized_strategy.enable_hierarchy_analysis:
            # Use Phase 2 search
            search_result = self.enhanced_search_with_legal_hierarchy(query, session_id, limit)
            search_type = "hierarchy_analysis"
        else:
            # Use Phase 1 search
            guided_result = self.enhanced_search_with_guidance(query, session_id, limit)
            search_result = {
                'query': query,
                'session_id': session_id,
                'mcp_guided_result': {
                    'search_results': [
                        {
                            'content': r.content,
                            'source': r.source,
                            'score': r.score,
                            'chunk_id': r.chunk_id,
                            'legal_domain': r.legal_domain
                        } for r in guided_result.search_results
                    ],
                    'agent_guidance': {
                        'recommended_strategy': guided_result.agent_guidance.recommended_strategy.value,
                        'confidence_level': guided_result.agent_guidance.confidence_level,
                        'user_intent': guided_result.agent_guidance.inferred_user_intent.value,
                        'suggested_follow_ups': guided_result.agent_guidance.suggested_follow_ups
                    }
                },
                'performance_metrics': {
                    'search_time_ms': guided_result.search_time_ms,
                    'guidance_generation_time_ms': guided_result.guidance_generation_time_ms,
                    'total_time_ms': guided_result.total_time_ms
                }
            }
            search_type = "bidirectional_guidance"
        
        search_time = (time.time() - search_start) * 1000
        
        # Step 3: Track performance for feedback learning
        feedback_start = time.time()
        
        # Calculate actual performance (simplified - in production would use more sophisticated metrics)
        actual_performance = self._calculate_actual_performance(search_result, optimized_strategy)
        
        # Track performance in feedback engine
        query_id = f"{session_id}_{int(time.time())}"
        await self.feedback_engine.track_query_performance(
            query_id, query, search_result, search_time, user_feedback
        )
        
        # Learn from results in adaptive optimizer
        await self.adaptive_optimizer.learn_from_results(
            query, optimized_strategy, actual_performance, user_feedback
        )
        
        feedback_time = (time.time() - feedback_start) * 1000
        total_time = (time.time() - start_time) * 1000
        
        # Step 4: Get learning insights
        learning_insights = await self.feedback_engine.get_learning_insights()
        adaptive_insights = await self.adaptive_optimizer.get_adaptive_insights()
        
        # Step 5: Create comprehensive intelligent result
        intelligent_result = {
            'query': query,
            'session_id': session_id,
            'search_type': search_type,
            
            # Core search results (from Phase 1 or 2)
            'search_results': search_result,
            
            # Phase 3: Optimization and Learning
            'optimization_strategy': {
                'strategy_id': optimized_strategy.strategy_id,
                'base_strategy': optimized_strategy.base_strategy,
                'search_scope': optimized_strategy.search_scope.value,
                'filter_strategy': optimized_strategy.filter_strategy.value,
                'include_cross_source': optimized_strategy.include_cross_source,
                'enable_hierarchy_analysis': optimized_strategy.enable_hierarchy_analysis,
                'query_expansions': optimized_strategy.query_expansions,
                'boost_terms': optimized_strategy.boost_terms,
                'confidence': optimized_strategy.confidence,
                'expected_performance': optimized_strategy.expected_performance,
                'risk_level': optimized_strategy.risk_level
            },
            
            # Learning and adaptation
            'learning_insights': [
                {
                    'type': insight.insight_type,
                    'description': insight.description,
                    'confidence': insight.confidence,
                    'recommendations': insight.actionable_recommendations
                }
                for insight in learning_insights[-3:]  # Last 3 insights
            ],
            
            'adaptive_insights': [
                {
                    'type': insight.insight_type,
                    'description': insight.description,
                    'confidence': insight.confidence,
                    'recommendations': insight.actionable_recommendations
                }
                for insight in adaptive_insights[-3:]  # Last 3 insights
            ],
            
            # Performance metrics
            'performance_metrics': {
                'optimization_time_ms': optimization_time,
                'search_time_ms': search_time,
                'feedback_learning_time_ms': feedback_time,
                'total_time_ms': total_time,
                'actual_performance': actual_performance,
                'expected_performance': optimized_strategy.expected_performance,
                'performance_delta': actual_performance - optimized_strategy.expected_performance
            },
            
            # System intelligence indicators
            'intelligence_indicators': {
                'adaptive_rules_applied': len([adj for adj in [] if adj]),  # Would track actual rules
                'learning_insights_generated': len(learning_insights),
                'optimization_confidence': optimized_strategy.confidence,
                'system_learning_status': 'active' if len(learning_insights) > 0 else 'initial'
            }
        }
        
        if self.verbose:
            self.logger.info(
                f"MCP Phase 3 complete: "
                f"strategy={optimized_strategy.base_strategy}, "
                f"performance={actual_performance:.2f} (expected={optimized_strategy.expected_performance:.2f}), "
                f"insights={len(learning_insights)}, "
                f"time={total_time:.1f}ms"
            )
        
        return intelligent_result
    
    def _calculate_actual_performance(
        self, 
        search_result: Dict[str, Any], 
        strategy: Any
    ) -> float:
        """Calculate actual performance of the search (simplified implementation)"""
        
        try:
            # Base performance from search results
            base_performance = 0.7  # Default
            
            if 'mcp_guided_result' in search_result:
                # Phase 1 results
                results = search_result['mcp_guided_result'].get('search_results', [])
                if results:
                    avg_score = sum(r.get('score', 0.5) for r in results) / len(results)
                    base_performance = avg_score
                
                # Factor in guidance confidence
                guidance = search_result['mcp_guided_result'].get('agent_guidance', {})
                guidance_confidence = guidance.get('confidence_level', 0.7)
                base_performance = (base_performance + guidance_confidence) / 2
            
            elif 'cross_source_analysis' in search_result:
                # Phase 2 results with legal hierarchy
                cross_analysis = search_result.get('cross_source_analysis', {})
                confidence_score = cross_analysis.get('confidence_score', 0.7)
                base_performance = confidence_score
            
            # Adjust based on strategy success indicators
            if hasattr(strategy, 'include_cross_source') and strategy.include_cross_source:
                if 'cross_source_analysis' in search_result:
                    base_performance += 0.1  # Bonus for successful cross-source
            
            return min(1.0, max(0.0, base_performance))
            
        except Exception as e:
            self.logger.error(f"Error calculating actual performance: {e}")
            return 0.5
    
    async def get_system_analytics(self) -> Dict[str, Any]:
        """
        Get comprehensive analytics about the entire MCP system performance
        """
        try:
            # Get feedback engine analytics
            feedback_analytics = self.feedback_engine.get_performance_analytics()
            
            # Get adaptive optimizer analytics
            optimization_analytics = self.adaptive_optimizer.get_optimization_analytics()
            
            # Get learning insights
            learning_insights = await self.feedback_engine.get_learning_insights()
            adaptive_insights = await self.adaptive_optimizer.get_adaptive_insights()
            
            # Combine all analytics
            system_analytics = {
                'system_overview': {
                    'phases_active': ['bidirectional_memory', 'cross_source_reasoning', 'feedback_loop'],
                    'total_queries_processed': len(self.performance_metrics),
                    'learning_status': 'active' if learning_insights else 'initial',
                    'optimization_status': 'active' if optimization_analytics.get('status') != 'no_data' else 'initial'
                },
                
                'feedback_engine': feedback_analytics,
                'adaptive_optimizer': optimization_analytics,
                
                'learning_insights': [
                    {
                        'type': insight.insight_type,
                        'description': insight.description,
                        'confidence': insight.confidence,
                        'recommendations': insight.actionable_recommendations
                    }
                    for insight in learning_insights
                ],
                
                'adaptive_insights': [
                    {
                        'type': insight.insight_type,
                        'description': insight.description,
                        'confidence': insight.confidence,
                        'recommendations': insight.actionable_recommendations
                    }
                    for insight in adaptive_insights
                ],
                
                'system_intelligence': {
                    'learning_capability': len(learning_insights) > 0,
                    'adaptive_optimization': optimization_analytics.get('status') != 'no_data',
                    'cross_source_reasoning': True,  # Always available
                    'bidirectional_guidance': True,  # Always available
                    'continuous_improvement': len(learning_insights) > 0 and optimization_analytics.get('status') != 'no_data'
                }
            }
            
            return system_analytics
            
        except Exception as e:
            self.logger.error(f"Error generating system analytics: {e}")
            return {'status': 'error', 'message': str(e)}
    
    def demonstrate_bidirectional_capability(self, query: str) -> Dict[str, Any]:
        """
        Demonstrate the bidirectional MCP capability for testing/demo purposes
        """
        result = self.enhanced_search_with_guidance(query, session_id="demo_session")
        
        return {
            "query": query,
            "traditional_search_results": len(result.search_results),
            "agent_guidance_provided": {
                "strategy": result.agent_guidance.recommended_strategy.value,
                "confidence": result.agent_guidance.confidence_level,
                "user_intent": result.agent_guidance.inferred_user_intent.value,
                "follow_up_suggestions": result.agent_guidance.suggested_follow_ups,
                "complexity": result.agent_guidance.search_complexity.value,
                "requires_multi_hop": result.agent_guidance.requires_multi_hop,
                "requires_cross_domain": result.agent_guidance.requires_cross_domain
            },
            "conversation_context": {
                "entities_tracked": len(result.conversation_context.entities) if result.conversation_context else 0,
                "query_history_length": len(result.conversation_context.query_history) if result.conversation_context else 0,
                "legal_domains": result.conversation_context.legal_domains if result.conversation_context else []
            },
            "performance": {
                "search_time_ms": result.search_time_ms,
                "guidance_time_ms": result.guidance_generation_time_ms,
                "total_time_ms": result.total_time_ms
            },
            "revolutionary_features": {
                "bidirectional_memory": True,
                "agent_guidance": True,
                "context_awareness": True,
                "intelligent_planning": True
            }
        }

# Export classes for external use
__all__ = ['MCPInterface', 'MCPGuidedResult', 'AgentGuidance'] 