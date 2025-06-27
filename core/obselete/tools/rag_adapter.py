#!/usr/bin/env python3
"""
RAG Adapter - Clean interface between AI-Agent and JAILA RAG System
Uses adapter pattern to avoid shared dependencies between systems
"""

import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class RAGResult:
    """Standardized result from RAG operations"""
    answer: str
    sources: List[Dict[str, Any]]
    confidence: float
    metadata: Dict[str, Any]
    execution_time: float = 0.0
    status: str = "success"

class RAGAdapter:
    """
    Clean interface to JAILA RAG System
    
    Provides Agent system with access to RAG tools without direct dependencies
    Uses adapter pattern for loose coupling
    """
    
    def __init__(self):
        """Initialize RAG Adapter with lazy loading"""
        self.simple_rag = None
        self.multihop_rag = None
        self.enhanced_multihop_rag = None
        self.ai_enhanced_rag = None
        self._initialize_rag_systems()
    
    def _initialize_rag_systems(self):
        """Initialize RAG systems with error handling"""
        try:
            # Import RAG system components
            from core.rag_system.simple_rag import SimpleRAG, RAGConfig
            from core.rag_system.multihop_rag import MultihopRAG
            from core.rag_system.enhanced_multihop_rag import EnhancedMultihopRAG
            
            # Initialize with default configs
            config = RAGConfig(verbose=False, max_documents=4)
            
            self.simple_rag = SimpleRAG(config)
            self.multihop_rag = MultihopRAG(config)
            self.enhanced_multihop_rag = EnhancedMultihopRAG(config)
            
            logger.info("✅ RAG systems initialized successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize RAG systems: {e}")
            raise RuntimeError(f"RAG system initialization failed: {e}")
    
    def get_available_tools(self) -> List[str]:
        """Get list of available RAG tools"""
        return [
            "simple_search",
            "multihop_search", 
            "enhanced_search",
            "analyze_with_llm"
        ]
    
    def get_tool_description(self, tool_name: str) -> str:
        """Get description of a specific RAG tool"""
        descriptions = {
            "simple_search": "Basic RAG search for precise lookups and direct questions",
            "multihop_search": "Multi-hop reasoning for complex research questions",
            "enhanced_search": "Enhanced multi-hop with graph integration for complex legal analysis",
            "analyze_with_llm": "Direct LLM analysis for interpretation and reasoning"
        }
        return descriptions.get(tool_name, "Unknown tool")
    
    def simple_search(self, query: str) -> RAGResult:
        """
        Execute simple RAG search
        
        Best for: Precise lookups, direct questions, specific legal provisions
        """
        try:
            import time
            start_time = time.time()
            
            if not self.simple_rag:
                raise RuntimeError("SimpleRAG not initialized")
            
            # Execute search using SimpleRAG.ask method
            response = self.simple_rag.ask(query)
            
            execution_time = time.time() - start_time
            
            # Convert to standardized format
            return RAGResult(
                answer=response.answer,
                sources=response.sources,
                confidence=response.confidence,
                metadata=response.metadata,
                execution_time=execution_time,
                status="success"
            )
            
        except Exception as e:
            logger.error(f"Simple search failed: {e}")
            return RAGResult(
                answer=f"Simple search failed: {str(e)}",
                sources=[],
                confidence=0.0,
                metadata={"error": str(e)},
                status="error"
            )
    
    def multihop_search(self, query: str) -> RAGResult:
        """
        Execute multi-hop RAG search
        
        Best for: Complex research questions, multi-step reasoning, legal analysis
        """
        try:
            import time
            start_time = time.time()
            
            if not self.multihop_rag:
                logger.warning("MultihopRAG not initialized, falling back to simple search")
                return self.simple_search(query)
            
            # Execute search using MultihopRAG.ask method
            response = self.multihop_rag.ask(query)
            
            execution_time = time.time() - start_time
            
            # Handle different response types more robustly
            if hasattr(response, 'final_answer'):
                answer = response.final_answer
            elif hasattr(response, 'answer'):
                answer = response.answer
            else:
                answer = str(response)
            
            if hasattr(response, 'total_confidence'):
                confidence = response.total_confidence
            elif hasattr(response, 'confidence'):
                confidence = response.confidence
            else:
                confidence = 0.7  # Default confidence
            
            # Extract sources safely
            sources = self._extract_multihop_sources(response)
            
            # Extract metadata safely
            metadata = {}
            if hasattr(response, 'hops') and response.hops:
                metadata["hops"] = len(response.hops)
            elif hasattr(response, 'hop_count'):
                metadata["hops"] = response.hop_count
            else:
                metadata["hops"] = 1
                
            if hasattr(response, 'metadata'):
                metadata.update(response.metadata)
            
            # Convert to standardized format
            return RAGResult(
                answer=answer,
                sources=sources,
                confidence=confidence,
                metadata=metadata,
                execution_time=execution_time,
                status="success"
            )
            
        except Exception as e:
            logger.error(f"Multihop search failed: {e}, falling back to simple search")
            # Fallback to simple search to ensure Agent gets a response
            try:
                return self.simple_search(query)
            except Exception as fallback_error:
                logger.error(f"Fallback simple search also failed: {fallback_error}")
                return RAGResult(
                    answer=f"Both multihop and simple search failed. Multihop error: {str(e)}, Simple search error: {str(fallback_error)}",
                    sources=[],
                    confidence=0.0,
                    metadata={"error": str(e), "fallback_error": str(fallback_error)},
                    status="error"
                )
    
    def ai_enhanced_search(self, query: str) -> RAGResult:
        """
        Execute AI-enhanced search for cross-law coordination
        
        Best for: Cross-law coordination, udlandslempelse, coordination between laws
        """
        try:
            import time
            start_time = time.time()
            
            # Try to use AI-Enhanced RAG system if available
            try:
                from core.rag_system.retrieval.perform_ai_enhanced import perform_ai_enhanced_search
                
                # Execute AI-Enhanced search
                response = perform_ai_enhanced_search(query)
                
                execution_time = time.time() - start_time
                
                return RAGResult(
                    answer=response.get('answer', 'No answer provided'),
                    sources=response.get('sources', []),
                    confidence=response.get('confidence', 0.8),
                    metadata={
                        "search_type": "ai_enhanced",
                        "relations_used": response.get('relations_used', [])
                    },
                    execution_time=execution_time,
                    status="success"
                )
                
            except ImportError:
                # Fallback to enhanced multihop search
                logger.info("AI-Enhanced RAG not available, falling back to enhanced search")
                return self.enhanced_search(query)
                
        except Exception as e:
            logger.error(f"AI-Enhanced search failed: {e}")
            # Fallback to multihop search
            logger.info("Falling back to multihop search")
            return self.multihop_search(query)
    
    def enhanced_search(self, query: str) -> RAGResult:
        """
        Execute enhanced multi-hop search with graph integration
        
        Best for: Cross-law coordination, complex legal relationships, comprehensive analysis
        """
        try:
            import time
            start_time = time.time()
            
            if not self.enhanced_multihop_rag:
                raise RuntimeError("EnhancedMultihopRAG not initialized")
            
            # Execute search using EnhancedMultihopRAG.ask method
            response = self.enhanced_multihop_rag.ask(query)
            
            execution_time = time.time() - start_time
            
            # Convert to standardized format
            return RAGResult(
                answer=response.final_answer,
                sources=self._extract_enhanced_sources(response),
                confidence=response.total_confidence,
                metadata={
                    "hops": len(response.hops),
                    "graph_guided_hops": response.graph_guided_hops,
                    "graph_nodes": response.total_graph_nodes,
                    "complexity": response.metadata.get("complexity", "unknown")
                },
                execution_time=execution_time,
                status="success"
            )
            
        except Exception as e:
            logger.error(f"Enhanced search failed: {e}")
            # Fallback to multihop search
            logger.info("Falling back to multihop search")
            return self.multihop_search(query)
    
    def analyze_with_llm(self, query: str, context: str = "") -> RAGResult:
        """
        Direct LLM analysis without RAG retrieval
        
        Best for: Interpretation, reasoning about provided facts, analysis of given information
        """
        try:
            import time
            start_time = time.time()
            
            # Use simple RAG's LLM interface for direct analysis
            if not self.simple_rag:
                raise RuntimeError("SimpleRAG not initialized")
            
            # Create a prompt for direct analysis
            analysis_prompt = f"""
            Analyser følgende juridiske spørgsmål og giv en struktureret vurdering:
            
            Spørgsmål: {query}
            
            {f"Kontekst: {context}" if context else ""}
            
            Giv en juridisk analyse med:
            1. Identifikation af juridiske spørgsmål
            2. Relevante juridiske principper
            3. Analyse og vurdering
            4. Konklusion
            """
            
            # Use LLM interface directly
            response = self.simple_rag.llm_interface.generate_response(
                system_prompt="Du er en juridisk ekspert der laver strukturerede analyser.",
                user_prompt=analysis_prompt
            )
            
            execution_time = time.time() - start_time
            
            return RAGResult(
                answer=response,
                sources=[],
                confidence=0.7,  # Medium confidence for direct analysis
                metadata={
                    "analysis_type": "direct_llm",
                    "has_context": bool(context)
                },
                execution_time=execution_time,
                status="success"
            )
            
        except Exception as e:
            logger.error(f"LLM analysis failed: {e}")
            return RAGResult(
                answer=f"LLM analysis failed: {str(e)}",
                sources=[],
                confidence=0.0,
                metadata={"error": str(e)},
                status="error"
            )
    
    def _extract_multihop_sources(self, response) -> List[Dict[str, Any]]:
        """Extract sources from multihop response"""
        sources = []
        
        try:
            # Try different ways to extract sources
            if hasattr(response, 'hops') and response.hops:
                for hop in response.hops:
                    if hasattr(hop, 'documents'):
                        sources.extend(hop.documents)
                    elif hasattr(hop, 'sources'):
                        sources.extend(hop.sources)
            elif hasattr(response, 'sources'):
                sources = response.sources
            elif hasattr(response, 'documents'):
                sources = response.documents
            else:
                # Fallback: try to extract from response attributes
                for attr_name in ['chunks', 'results', 'data']:
                    if hasattr(response, attr_name):
                        attr_value = getattr(response, attr_name)
                        if isinstance(attr_value, list):
                            sources = attr_value
                            break
        except Exception as e:
            logger.warning(f"Could not extract sources from multihop response: {e}")
            sources = []
        
        return sources
    
    def _extract_enhanced_sources(self, response) -> List[Dict[str, Any]]:
        """Extract sources from enhanced multihop response"""
        sources = []
        for hop in response.hops:
            sources.extend(hop.documents)
        return sources
    
    def get_system_status(self) -> Dict[str, str]:
        """Get status of RAG systems"""
        return {
            "simple_rag": "✅ Ready" if self.simple_rag else "❌ Not initialized",
            "multihop_rag": "✅ Ready" if self.multihop_rag else "❌ Not initialized", 
            "enhanced_multihop_rag": "✅ Ready" if self.enhanced_multihop_rag else "❌ Not initialized",
            "total_tools": len(self.get_available_tools())
        }
    
    def search_rag(self, query: str) -> List[Dict[str, Any]]:
        """
        RAG search function for hybrid Phase 5A system
        
        Returns List[Dict] format expected by enhanced_subsumption_system
        FIXED: Uses simple search instead of multihop to avoid 25+ session loops
        """
        try:
            # FIXED: Use simple search instead of multihop (avoids 50+ minute loops)
            result = self.simple_search(query)
            
            # Return sources in expected format
            if result.status == "success" and result.sources:
                return result.sources
            else:
                # Fallback: create a source from the answer
                return [{
                    "content": result.answer,
                    "title": "RAG Search Result",
                    "chunk_id": f"rag_search_{hash(query) % 10000}",
                    "relevance_score": result.confidence,
                    "source": "RAG System",
                    "legal_domain": "general"
                }]
                
        except Exception as e:
            logger.error(f"search_rag failed: {e}")
            # Return error as source
            return [{
                "content": f"RAG search failed: {str(e)}",
                "title": "Error",
                "chunk_id": "error",
                "relevance_score": 0.0,
                "source": "RAG System Error",
                "legal_domain": "error"
            }] 