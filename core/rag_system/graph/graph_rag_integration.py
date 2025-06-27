#!/usr/bin/env python3
"""
Graph RAG Integration Layer
Seamlessly integrates graph retriever with existing Simple and Multihop RAG
"""

import logging
from typing import List, Dict, Optional, Any
from dataclasses import dataclass

from .graph_manager import GraphManager
from .graph_retriever import GraphRetriever, GraphRetrievedChunk, RetrievedChunk
from .legal_graph import LegalGraph

logger = logging.getLogger(__name__)


@dataclass
class GraphRAGConfig:
    """Configuration for Graph RAG integration"""
    enable_graph: bool = True
    fallback_to_semantic: bool = True
    hybrid_weight: float = 0.7  # Weight for graph vs semantic
    auto_load_default_graph: bool = True
    default_graph_path: Optional[str] = None
    max_hops: int = 2
    enable_relation_expansion: bool = True
    cache_subgraphs: bool = True


class GraphRAGIntegration:
    """Integration layer for Graph RAG functionality"""
    
    def __init__(self, 
                 semantic_retriever: Any = None,  # Changed from HybridRetriever
                 config: GraphRAGConfig = None,
                 graphs_directory: str = "data/graphs"):
        """
        Initialize Graph RAG integration
        
        Args:
            semantic_retriever: Existing semantic retriever as fallback
            config: Configuration for graph integration
            graphs_directory: Directory for storing graph files
        """
        self.semantic_retriever = semantic_retriever
        self.config = config or GraphRAGConfig()
        
        # Initialize graph manager
        self.graph_manager = GraphManager(graphs_directory)
        
        # Initialize graph retriever
        self.graph_retriever = None
        self._initialize_graph_retriever()
        
        logger.info("🔗 Graph RAG Integration initialized")
    
    def _initialize_graph_retriever(self):
        """Initialize the graph retriever with fallback"""
        try:
            # Get active graph from graph manager
            active_graph = self.graph_manager.get_active_graph()
            if not active_graph:
                # Try to create a default graph first
                self.create_default_graph()
                active_graph = self.graph_manager.get_active_graph()
            
            if active_graph:
                self.graph_retriever = GraphRetriever(graph=active_graph)
                logger.info("✅ Graph retriever initialized successfully")
            else:
                logger.warning("⚠️ No active graph available for retriever")
                self.graph_retriever = None
            
            # Auto-load default graph if configured
            if self.config.auto_load_default_graph and self.config.default_graph_path:
                self.load_default_graph()
            elif self.config.auto_load_default_graph and not active_graph:
                # Create default Ligningsloven graph
                self.create_default_graph()
                
        except Exception as e:
            logger.error(f"❌ Failed to initialize graph retriever: {e}")
            self.graph_retriever = None
    
    def load_default_graph(self) -> bool:
        """Load the default graph from configured path"""
        if not self.config.default_graph_path:
            logger.warning("⚠️ No default graph path configured")
            return False
        
        try:
            success = self.graph_manager.load_graph_from_file(
                self.config.default_graph_path,
                "default_ligningsloven",
                auto_activate=True
            )
            
            if success:
                logger.info("✅ Default Ligningsloven graph loaded successfully")
            return success
            
        except Exception as e:
            logger.error(f"❌ Failed to load default graph: {e}")
            return False
    
    def create_default_graph(self) -> bool:
        """Create default Ligningsloven graph"""
        try:
            success = self.graph_manager.create_new_graph(
                "ligningsloven_v1",
                auto_activate=True
            )
            
            if success:
                logger.info("✅ Default Ligningsloven graph created successfully")
                # Optionally save it
                self.graph_manager.save_graph_to_file("ligningsloven_v1")
            return success
            
        except Exception as e:
            logger.error(f"❌ Failed to create default graph: {e}")
            return False
    
    def retrieve_with_graph(self, query: str, top_k: int = 5, 
                           **kwargs) -> List[RetrievedChunk]:
        """
        Enhanced retrieval using graph + semantic hybrid approach
        
        Args:
            query: Search query
            top_k: Number of results to return
            **kwargs: Additional graph parameters
        
        Returns:
            List of retrieved chunks with graph enhancement
        """
        logger.debug(f"🔍 Graph retrieval for: {query[:100]}...")
        
        # Check if graph retrieval is available
        if (self.config.enable_graph and 
            self.graph_retriever and 
            self.graph_manager.get_active_graph()):
            
            try:
                # Prepare graph-specific filters
                filters = self._prepare_graph_filters(kwargs)
                
                # Perform graph retrieval using hybrid method
                graph_result = self.graph_retriever.retrieve_hybrid(
                    query=query,
                    law_sources=filters.get('law_sources'),
                    max_results=top_k
                )
                
                # Convert GraphRetrievalResult to RetrievedChunk format
                results = []
                if hasattr(graph_result, 'nodes'):
                    for node in graph_result.nodes:
                        chunk = RetrievedChunk(
                            content=node.content,
                            source=f"{node.law_source} {node.paragraph}",
                            score=node.metadata.get('similarity_score', 0.0),
                            metadata=node.metadata
                        )
                        results.append(chunk)
                elif isinstance(graph_result, list):
                    results = graph_result
                else:
                    results = []
                
                logger.debug(f"📊 Graph retrieval returned {len(results)} results")
                return results
                
            except Exception as e:
                logger.error(f"❌ Graph retrieval failed: {e}")
                # Fall back to semantic retrieval
                
        # Fallback to semantic retrieval
        logger.debug("🔄 Falling back to semantic retrieval")
        return self._semantic_fallback_retrieve(query, top_k)
    
    def _semantic_fallback_retrieve(self, query: str, top_k: int) -> List[RetrievedChunk]:
        """Fallback semantic retrieval with compatibility handling"""
        if self.semantic_retriever:
            try:
                # Try different method names for compatibility
                if hasattr(self.semantic_retriever, 'retrieve'):
                    results = self.semantic_retriever.retrieve(query, top_k)
                elif hasattr(self.semantic_retriever, 'search'):
                    results = self.semantic_retriever.search(query, top_k)
                else:
                    logger.warning("⚠️ Semantic retriever has no compatible method")
                    return []
                
                # Convert to RetrievedChunk format if needed
                formatted_results = []
                for result in results:
                    if not isinstance(result, RetrievedChunk):
                        # Try to convert from different formats
                        chunk = RetrievedChunk(
                            content=getattr(result, 'content', str(result)),
                            source=getattr(result, 'source', 'unknown'),
                            score=getattr(result, 'score', 0.0),
                            metadata=getattr(result, 'metadata', {})
                        )
                        formatted_results.append(chunk)
                    else:
                        formatted_results.append(result)
                
                return formatted_results
                
            except Exception as e:
                logger.error(f"❌ Semantic fallback failed: {e}")
                return []
        else:
            return []
    
    def _prepare_graph_filters(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare graph-specific filters from kwargs"""
        filters = {}
        
        # Extract graph-specific parameters
        if 'relation_types' in kwargs:
            filters['relation_types'] = kwargs['relation_types']
        
        if 'max_hops' in kwargs:
            filters['max_hops'] = kwargs['max_hops']
        else:
            filters['max_hops'] = self.config.max_hops
        
        # Enable relation expansion if configured
        if self.config.enable_relation_expansion:
            filters['expand_relations'] = True
        
        return filters
    
    def get_relation_context(self, paragraph: str, relation_type: str) -> List[Dict[str, Any]]:
        """Get legal context around a specific paragraph and relation type"""
        if not self.graph_retriever:
            return []
        
        try:
            from .graph_interface import RelationType
            rel_type = RelationType(relation_type.upper())
            
            results = self.graph_retriever.get_relation_context(paragraph, rel_type)
            
            # Convert to simple dict format
            context = []
            for result in results:
                context.append({
                    'content': result.content,
                    'source': result.source,
                    'relation_types': [rt.value for rt in result.relation_types],
                    'score': result.score
                })
            
            return context
            
        except Exception as e:
            logger.error(f"❌ Failed to get relation context: {e}")
            return []
    
    def explain_legal_connection(self, start_paragraph: str, end_paragraph: str) -> Dict[str, Any]:
        """Explain the legal connection between two paragraphs"""
        if not self.graph_retriever:
            return {'error': 'Graph retriever not available'}
        
        try:
            explanation = self.graph_retriever.explain_relation_path(start_paragraph, end_paragraph)
            return explanation
            
        except Exception as e:
            logger.error(f"❌ Failed to explain legal connection: {e}")
            return {'error': str(e)}
    
    def update_graph(self, graph_file_path: str, version_id: str) -> bool:
        """
        Hot-swap to a new graph version
        
        Args:
            graph_file_path: Path to new graph file
            version_id: Version identifier for the new graph
        
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"🔄 Updating graph to version {version_id}")
            
            # Load new graph
            success = self.graph_manager.load_graph_from_file(
                graph_file_path,
                version_id,
                auto_activate=True
            )
            
            if success:
                logger.info(f"✅ Successfully updated to graph version {version_id}")
                
                # Mark old versions as deprecated (except the new one)
                for old_version in self.graph_manager.list_graphs():
                    if old_version != version_id:
                        self.graph_manager.mark_deprecated(old_version)
                
                # Cleanup deprecated versions
                cleaned = self.graph_manager.cleanup_deprecated()
                if cleaned > 0:
                    logger.info(f"🧹 Cleaned up {cleaned} deprecated graph versions")
                
                return True
            else:
                logger.error(f"❌ Failed to load new graph version {version_id}")
                return False
                
        except Exception as e:
            logger.error(f"❌ Graph update failed: {e}")
            return False
    
    def get_graph_status(self) -> Dict[str, Any]:
        """Get comprehensive status of graph system"""
        status = {
            'enabled': self.config.enable_graph,
            'retriever_available': self.graph_retriever is not None,
            'active_graph': self.graph_manager.active_graph,
            'config': {
                'hybrid_weight': self.config.hybrid_weight,
                'max_hops': self.config.max_hops,
                'enable_relation_expansion': self.config.enable_relation_expansion,
                'fallback_to_semantic': self.config.fallback_to_semantic
            }
        }
        
        # Add manager status
        manager_status = self.graph_manager.get_status_report()
        status.update(manager_status)
        
        return status
    
    def health_check(self) -> Dict[str, Any]:
        """Perform comprehensive health check"""
        health = {
            'overall_healthy': True,
            'components': {},
            'issues': []
        }
        
        # Check graph manager
        try:
            manager_health = self.graph_manager.health_check()
            health['components']['graph_manager'] = manager_health
            if not manager_health['healthy']:
                health['overall_healthy'] = False
                health['issues'].extend(manager_health['issues'])
        except Exception as e:
            health['overall_healthy'] = False
            health['issues'].append(f"Graph manager health check failed: {e}")
        
        # Check graph retriever
        if self.graph_retriever:
            health['components']['graph_retriever'] = {'healthy': True}
        else:
            health['overall_healthy'] = False
            health['components']['graph_retriever'] = {'healthy': False}
            health['issues'].append("Graph retriever not initialized")
        
        # Check semantic retriever fallback
        if self.semantic_retriever:
            health['components']['semantic_fallback'] = {'healthy': True}
        else:
            health['issues'].append("No semantic fallback available")
        
        return health
    
    def get_retrieval_stats(self) -> Dict[str, Any]:
        """Get retrieval statistics and performance metrics"""
        stats = {
            'graph_enabled': self.config.enable_graph,
            'active_graph_info': None,
            'fallback_available': self.semantic_retriever is not None
        }
        
        # Get active graph statistics
        active_graph = self.graph_manager.get_active_graph()
        if active_graph:
            stats['active_graph_info'] = active_graph.get_statistics()
        
        return stats


# Convenience function for easy integration
def create_graph_rag_integration(semantic_retriever: Any = None,
                                enable_graph: bool = True,
                                graphs_directory: str = "data/graphs") -> GraphRAGIntegration:
    """
    Create a Graph RAG integration with sensible defaults
    
    Args:
        semantic_retriever: Existing semantic retriever
        enable_graph: Whether to enable graph functionality
        graphs_directory: Directory for graph storage
    
    Returns:
        Configured GraphRAGIntegration instance
    """
    config = GraphRAGConfig(
        enable_graph=enable_graph,
        fallback_to_semantic=True,
        hybrid_weight=0.7,
        auto_load_default_graph=enable_graph,
        max_hops=2,
        enable_relation_expansion=True,
        cache_subgraphs=True
    )
    
    return GraphRAGIntegration(
        semantic_retriever=semantic_retriever,
        config=config,
        graphs_directory=graphs_directory
    ) 