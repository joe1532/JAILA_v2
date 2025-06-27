#!/usr/bin/env python3
"""
Multi-Law Graph Retriever for Danish Legal System
Supports retrieval across multiple laws with bidirectional relations
"""

import logging
from typing import List, Dict, Optional, Set, Tuple, Any
from dataclasses import dataclass

from .graph_interface import GraphInterface, GraphNode, GraphEdge, RelationType
from .legal_graph import LegalGraph

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """Standard retrieved chunk format for compatibility"""
    content: str
    source: str
    score: float
    metadata: Dict[str, Any]


@dataclass
class GraphRetrievedChunk(RetrievedChunk):
    """Graph-enhanced retrieved chunk with relation information"""
    relation_paths: List[List[GraphEdge]] = None
    law_source: str = None
    paragraph_id: str = None
    connected_paragraphs: List[str] = None


@dataclass
class GraphRetrievalResult:
    """Result from graph retrieval with context"""
    nodes: List[GraphNode]
    edges: List[GraphEdge]
    paths: List[List[GraphEdge]]
    query_context: Dict[str, Any]
    law_sources: Set[str]
    relation_types: Set[RelationType]
    retrieval_method: str
    confidence_score: float = 0.0


class GraphRetriever:
    """Multi-law graph retriever with advanced traversal capabilities"""
    
    def __init__(self, graph: GraphInterface):
        self.graph = graph
        self.supported_laws = set()
        
        # Initialize supported laws if graph supports it
        if hasattr(graph, 'get_supported_laws'):
            self.supported_laws = set(graph.get_supported_laws())
    
    def retrieve_semantic(self, 
                         query: str, 
                         top_k: int = 5,
                         law_sources: Optional[List[str]] = None,
                         include_relations: bool = True) -> GraphRetrievalResult:
        """Semantic retrieval across specified laws"""
        logger.info(f"🔍 Semantic retrieval: '{query}' across {law_sources or 'all laws'}")
        
        try:
            # Perform semantic search
            nodes = self.graph.semantic_search(
                query=query,
                top_k=top_k,
                law_sources=law_sources
            )
            
            edges = []
            paths = []
            law_sources_found = set()
            relation_types_found = set()
            
            if include_relations and nodes:
                # Get relations for top nodes
                for node in nodes[:3]:  # Limit to top 3 to avoid explosion
                    neighbors = self.graph.get_neighbors(
                        node.id,
                        law_sources=law_sources
                    )
                    
                    for neighbor_node, edge in neighbors:
                        edges.append(edge)
                        relation_types_found.add(edge.relation_type)
                        
                        if neighbor_node.law_source:
                            law_sources_found.add(neighbor_node.law_source)
            
            # Collect law sources from nodes
            for node in nodes:
                if node.law_source:
                    law_sources_found.add(node.law_source)
            
            # Calculate confidence based on similarity scores
            confidence = 0.0
            if nodes:
                similarities = [
                    node.metadata.get('similarity_score', 0.0) 
                    for node in nodes 
                    if node.metadata
                ]
                confidence = sum(similarities) / len(similarities) if similarities else 0.0
            
            return GraphRetrievalResult(
                nodes=nodes,
                edges=edges,
                paths=paths,
                query_context={'query': query, 'method': 'semantic'},
                law_sources=law_sources_found,
                relation_types=relation_types_found,
                retrieval_method='semantic',
                confidence_score=confidence
            )
            
        except Exception as e:
            logger.error(f"❌ Semantic retrieval failed: {e}")
            return self._empty_result(query, 'semantic')
    
    def retrieve_by_relation(self,
                           start_node_id: str,
                           relation_type: RelationType,
                           depth: int = 2,
                           law_sources: Optional[List[str]] = None) -> GraphRetrievalResult:
        """Retrieve nodes connected by specific relation type"""
        logger.info(f"🔗 Relation retrieval: {start_node_id} -> {relation_type.value} (depth={depth})")
        
        try:
            # Find nodes by relation
            nodes = self.graph.relation_search(
                node_id=start_node_id,
                relation_type=relation_type,
                depth=depth,
                law_sources=law_sources
            )
            
            # Get edges between found nodes
            edges = []
            law_sources_found = set()
            
            start_node = self.graph.get_node(start_node_id)
            if start_node and start_node.law_source:
                law_sources_found.add(start_node.law_source)
            
            for node in nodes:
                if node.law_source:
                    law_sources_found.add(node.law_source)
                
                # Get edges from start node to this node
                neighbors = self.graph.get_neighbors(
                    start_node_id,
                    relation_types=[relation_type],
                    law_sources=law_sources
                )
                
                for neighbor_node, edge in neighbors:
                    if neighbor_node.id == node.id:
                        edges.append(edge)
            
            return GraphRetrievalResult(
                nodes=nodes,
                edges=edges,
                paths=[],
                query_context={
                    'start_node': start_node_id,
                    'relation_type': relation_type.value,
                    'depth': depth
                },
                law_sources=law_sources_found,
                relation_types={relation_type},
                retrieval_method='relation',
                confidence_score=1.0 if nodes else 0.0
            )
            
        except Exception as e:
            logger.error(f"❌ Relation retrieval failed: {e}")
            return self._empty_result(start_node_id, 'relation')
    
    def retrieve_multihop(self,
                         start_node_id: str,
                         end_node_id: str,
                         max_hops: int = 3,
                         law_sources: Optional[List[str]] = None) -> GraphRetrievalResult:
        """Multi-hop retrieval between two nodes"""
        logger.info(f"🔄 Multihop retrieval: {start_node_id} -> {end_node_id} (max_hops={max_hops})")
        
        try:
            # Find paths between nodes
            paths = self.graph.find_path(
                start_node=start_node_id,
                end_node=end_node_id,
                max_hops=max_hops,
                allowed_laws=law_sources
            )
            
            # Collect all nodes and edges from paths
            nodes = []
            edges = []
            law_sources_found = set()
            relation_types_found = set()
            
            for path in paths:
                for edge in path:
                    edges.append(edge)
                    relation_types_found.add(edge.relation_type)
                    
                    # Get nodes from edges
                    from_node = self.graph.get_node(edge.from_node)
                    to_node = self.graph.get_node(edge.to_node)
                    
                    if from_node:
                        nodes.append(from_node)
                        if from_node.law_source:
                            law_sources_found.add(from_node.law_source)
                    
                    if to_node:
                        nodes.append(to_node)
                        if to_node.law_source:
                            law_sources_found.add(to_node.law_source)
            
            # Remove duplicates while preserving order
            unique_nodes = []
            seen_ids = set()
            for node in nodes:
                if node.id not in seen_ids:
                    unique_nodes.append(node)
                    seen_ids.add(node.id)
            
            # Calculate confidence based on path strength
            confidence = 0.0
            if paths:
                path_strengths = [
                    sum(edge.strength for edge in path) / len(path)
                    for path in paths
                ]
                confidence = max(path_strengths) if path_strengths else 0.0
            
            return GraphRetrievalResult(
                nodes=unique_nodes,
                edges=edges,
                paths=paths,
                query_context={
                    'start_node': start_node_id,
                    'end_node': end_node_id,
                    'max_hops': max_hops
                },
                law_sources=law_sources_found,
                relation_types=relation_types_found,
                retrieval_method='multihop',
                confidence_score=confidence
            )
            
        except Exception as e:
            logger.error(f"❌ Multihop retrieval failed: {e}")
            return self._empty_result(f"{start_node_id}->{end_node_id}", 'multihop')
    
    def retrieve_cross_law(self,
                          law1: str,
                          law2: str,
                          relation_types: Optional[List[RelationType]] = None) -> GraphRetrievalResult:
        """Retrieve relations between two different laws"""
        logger.info(f"🔀 Cross-law retrieval: {law1} <-> {law2}")
        
        try:
            if not hasattr(self.graph, 'find_cross_law_relations'):
                logger.warning("⚠️ Graph does not support cross-law relations")
                return self._empty_result(f"{law1}<->{law2}", 'cross_law')
            
            # Find cross-law relations
            cross_relations = self.graph.find_cross_law_relations(law1, law2)
            
            nodes = []
            edges = []
            relation_types_found = set()
            
            for from_node, to_node, edge in cross_relations:
                # Filter by relation type if specified
                if relation_types and edge.relation_type not in relation_types:
                    continue
                
                nodes.extend([from_node, to_node])
                edges.append(edge)
                relation_types_found.add(edge.relation_type)
            
            # Remove duplicate nodes
            unique_nodes = []
            seen_ids = set()
            for node in nodes:
                if node.id not in seen_ids:
                    unique_nodes.append(node)
                    seen_ids.add(node.id)
            
            return GraphRetrievalResult(
                nodes=unique_nodes,
                edges=edges,
                paths=[],
                query_context={
                    'law1': law1,
                    'law2': law2,
                    'relation_types': [rt.value for rt in relation_types] if relation_types else None
                },
                law_sources={law1.lower(), law2.lower()},
                relation_types=relation_types_found,
                retrieval_method='cross_law',
                confidence_score=1.0 if edges else 0.0
            )
            
        except Exception as e:
            logger.error(f"❌ Cross-law retrieval failed: {e}")
            return self._empty_result(f"{law1}<->{law2}", 'cross_law')
    
    def retrieve_subgraph(self,
                         center_node_id: str,
                         radius: int = 2,
                         law_sources: Optional[List[str]] = None) -> GraphRetrievalResult:
        """Retrieve subgraph around a center node"""
        logger.info(f"🎯 Subgraph retrieval: {center_node_id} (radius={radius})")
        
        try:
            # Get subgraph
            subgraph = self.graph.get_subgraph(
                center_node=center_node_id,
                radius=radius,
                law_sources=law_sources
            )
            
            # Extract nodes and edges from subgraph
            nodes = []
            edges = []
            law_sources_found = set()
            relation_types_found = set()
            
            # Get all nodes from subgraph
            if hasattr(subgraph, 'graph'):
                for node_id in subgraph.graph.nodes():
                    node = subgraph.get_node(node_id)
                    if node:
                        nodes.append(node)
                        if node.law_source:
                            law_sources_found.add(node.law_source)
                
                # Get all edges from subgraph
                for from_node, to_node, edge_data in subgraph.graph.edges(data=True):
                    edge = GraphEdge(
                        from_node=from_node,
                        to_node=to_node,
                        relation_type=RelationType(edge_data['relation_type']),
                        strength=edge_data.get('strength', 1.0),
                        description=edge_data.get('description')
                    )
                    edges.append(edge)
                    relation_types_found.add(edge.relation_type)
            
            return GraphRetrievalResult(
                nodes=nodes,
                edges=edges,
                paths=[],
                query_context={
                    'center_node': center_node_id,
                    'radius': radius
                },
                law_sources=law_sources_found,
                relation_types=relation_types_found,
                retrieval_method='subgraph',
                confidence_score=1.0 if nodes else 0.0
            )
            
        except Exception as e:
            logger.error(f"❌ Subgraph retrieval failed: {e}")
            return self._empty_result(center_node_id, 'subgraph')
    
    def retrieve_hybrid(self,
                       query: str,
                       law_sources: Optional[List[str]] = None,
                       max_results: int = 10) -> GraphRetrievalResult:
        """Hybrid retrieval combining semantic and structural approaches"""
        logger.info(f"🔄 Hybrid retrieval: '{query}' across {law_sources or 'all laws'}")
        
        try:
            # Step 1: Semantic search to find relevant nodes
            semantic_result = self.retrieve_semantic(
                query=query,
                top_k=5,
                law_sources=law_sources,
                include_relations=False
            )
            
            if not semantic_result.nodes:
                return semantic_result
            
            # Step 2: Expand with structural relations
            all_nodes = list(semantic_result.nodes)
            all_edges = []
            all_paths = []
            law_sources_found = semantic_result.law_sources.copy()
            relation_types_found = set()
            
            # For each semantic result, get its neighborhood
            for node in semantic_result.nodes[:3]:  # Limit to top 3
                neighbors = self.graph.get_neighbors(
                    node.id,
                    law_sources=law_sources
                )
                
                for neighbor_node, edge in neighbors:
                    all_edges.append(edge)
                    relation_types_found.add(edge.relation_type)
                    
                    # Add neighbor if not already included
                    if not any(n.id == neighbor_node.id for n in all_nodes):
                        all_nodes.append(neighbor_node)
                        if neighbor_node.law_source:
                            law_sources_found.add(neighbor_node.law_source)
            
            # Step 3: Find paths between top semantic results
            if len(semantic_result.nodes) >= 2:
                for i in range(min(2, len(semantic_result.nodes))):
                    for j in range(i + 1, min(3, len(semantic_result.nodes))):
                        paths = self.graph.find_path(
                            start_node=semantic_result.nodes[i].id,
                            end_node=semantic_result.nodes[j].id,
                            max_hops=2,
                            allowed_laws=law_sources
                        )
                        all_paths.extend(paths)
            
            # Limit results
            if len(all_nodes) > max_results:
                all_nodes = all_nodes[:max_results]
            
            # Calculate hybrid confidence
            semantic_confidence = semantic_result.confidence_score
            structural_confidence = len(all_edges) / max(1, len(all_nodes))
            hybrid_confidence = (semantic_confidence + structural_confidence) / 2
            
            return GraphRetrievalResult(
                nodes=all_nodes,
                edges=all_edges,
                paths=all_paths,
                query_context={
                    'query': query,
                    'method': 'hybrid',
                    'semantic_nodes': len(semantic_result.nodes),
                    'total_nodes': len(all_nodes)
                },
                law_sources=law_sources_found,
                relation_types=relation_types_found,
                retrieval_method='hybrid',
                confidence_score=hybrid_confidence
            )
            
        except Exception as e:
            logger.error(f"❌ Hybrid retrieval failed: {e}")
            return self._empty_result(query, 'hybrid')
    
    def get_law_overview(self, law_source: str) -> Dict[str, Any]:
        """Get overview statistics for a specific law"""
        try:
            if hasattr(self.graph, 'get_law_statistics'):
                return self.graph.get_law_statistics(law_source)
            else:
                logger.warning("⚠️ Graph does not support law statistics")
                return {}
        except Exception as e:
            logger.error(f"❌ Failed to get law overview for {law_source}: {e}")
            return {}
    
    def get_supported_laws(self) -> List[str]:
        """Get list of all supported laws in the graph"""
        try:
            if hasattr(self.graph, 'get_supported_laws'):
                return self.graph.get_supported_laws()
            else:
                return list(self.supported_laws)
        except Exception as e:
            logger.error(f"❌ Failed to get supported laws: {e}")
            return []
    
    def _empty_result(self, query: str, method: str) -> GraphRetrievalResult:
        """Create empty result for failed retrievals"""
        return GraphRetrievalResult(
            nodes=[],
            edges=[],
            paths=[],
            query_context={'query': query, 'method': method},
            law_sources=set(),
            relation_types=set(),
            retrieval_method=method,
            confidence_score=0.0
        )
    
    def format_result(self, result: GraphRetrievalResult) -> str:
        """Format retrieval result for display"""
        lines = [
            f"📊 Graph Retrieval Result ({result.retrieval_method})",
            f"   Query: {result.query_context}",
            f"   Confidence: {result.confidence_score:.2f}",
            f"   Laws: {', '.join(sorted(result.law_sources))}",
            f"   Relations: {', '.join(rt.value for rt in result.relation_types)}",
            "",
            f"📄 Nodes ({len(result.nodes)}):"
        ]
        
        for i, node in enumerate(result.nodes[:5], 1):  # Show top 5
            lines.append(f"   {i}. [{node.law_source}] {node.id}: {node.content[:100]}...")
        
        if len(result.nodes) > 5:
            lines.append(f"   ... and {len(result.nodes) - 5} more nodes")
        
        if result.edges:
            lines.extend([
                "",
                f"🔗 Relations ({len(result.edges)}):"
            ])
            
            for i, edge in enumerate(result.edges[:3], 1):  # Show top 3
                lines.append(f"   {i}. {edge.from_node} --[{edge.relation_type.value}]--> {edge.to_node}")
        
        if result.paths:
            lines.extend([
                "",
                f"🔄 Paths ({len(result.paths)}):"
            ])
            
            for i, path in enumerate(result.paths[:2], 1):  # Show top 2
                path_str = " -> ".join([path[0].from_node] + [edge.to_node for edge in path])
                lines.append(f"   {i}. {path_str}")
        
        return "\n".join(lines) 