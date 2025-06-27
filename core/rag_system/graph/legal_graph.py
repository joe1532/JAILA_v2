#!/usr/bin/env python3
"""
Generic Legal Graph Implementation for All Danish Laws
Supports multiple law sources with unified relation types and bidirectional traversal
"""

import networkx as nx
import pickle
import logging
from typing import List, Dict, Optional, Set, Tuple, Any
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .graph_interface import (
    GraphInterface, GraphNode, GraphEdge, GraphSchema, RelationType
)

logger = logging.getLogger(__name__)


class LegalGraph(GraphInterface):
    """NetworkX-based implementation of multi-law legal graph with bidirectional relations"""
    
    def __init__(self, version: str = "1.0"):
        self.version = version
        self.graph = nx.MultiDiGraph()  # Supports multiple edges between nodes
        self.embeddings_model = None
        self.node_embeddings: Dict[str, np.ndarray] = {}
        self._schema = None
        self.supported_laws: Set[str] = set()
        
        # Initialize embeddings model lazily
        self._init_embeddings_model()
    
    def _init_embeddings_model(self):
        """Initialize sentence transformer for semantic search"""
        try:
            self.embeddings_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
            logger.info("✅ Initialized multilingual embeddings model")
        except Exception as e:
            logger.warning(f"⚠️ Could not initialize embeddings model: {e}")
    
    def get_schema(self) -> GraphSchema:
        """Get graph schema for compatibility checking"""
        if self._schema is None:
            node_types = set()
            relation_types = set()
            
            for node in self.graph.nodes():
                node_data = self.graph.nodes[node]
                if 'law_source' in node_data:
                    node_types.add(node_data['law_source'])
            
            for _, _, edge_data in self.graph.edges(data=True):
                if 'relation_type' in edge_data:
                    relation_types.add(RelationType(edge_data['relation_type']))
            
            self._schema = GraphSchema(
                version=self.version,
                node_types=node_types,
                relation_types=relation_types,
                required_fields={'id', 'content', 'paragraph'}
            )
        
        return self._schema
    
    def add_law_source(self, law_name: str) -> bool:
        """Register a new law source in the graph"""
        try:
            self.supported_laws.add(law_name.lower())
            logger.info(f"✅ Added law source: {law_name}")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to add law source {law_name}: {e}")
            return False
    
    def get_supported_laws(self) -> List[str]:
        """Get list of all supported law sources"""
        return sorted(list(self.supported_laws))
    
    def add_node(self, node: GraphNode) -> bool:
        """Add a node to the graph"""
        try:
            # Automatically register law source
            if node.law_source:
                self.supported_laws.add(node.law_source.lower())
            
            self.graph.add_node(
                node.id,
                content=node.content,
                paragraph=node.paragraph,
                section=node.section,
                number=node.number,
                letter=node.letter,
                point=node.point,
                law_source=node.law_source,
                metadata=node.metadata or {}
            )
            
            # Generate embedding for semantic search
            if self.embeddings_model and node.content:
                embedding = self.embeddings_model.encode(node.content)
                self.node_embeddings[node.id] = embedding
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to add node {node.id}: {e}")
            return False
    
    def add_edge(self, edge: GraphEdge) -> bool:
        """Add an edge to the graph with automatic inverse edge creation"""
        try:
            # Add primary edge
            self.graph.add_edge(
                edge.from_node,
                edge.to_node,
                relation_type=edge.relation_type.value,
                strength=edge.strength,
                description=edge.description,
                key=f"{edge.relation_type.value}_{edge.from_node}_{edge.to_node}"
            )
            
            # Add inverse edge automatically for bidirectional traversal
            inverse_edge = edge.create_inverse()
            self.graph.add_edge(
                inverse_edge.from_node,
                inverse_edge.to_node,
                relation_type=inverse_edge.relation_type.value,
                strength=inverse_edge.strength,
                description=inverse_edge.description,
                key=f"{inverse_edge.relation_type.value}_{inverse_edge.from_node}_{inverse_edge.to_node}"
            )
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to add edge {edge.from_node} -> {edge.to_node}: {e}")
            return False
    
    def get_node(self, node_id: str) -> Optional[GraphNode]:
        """Get specific node by ID"""
        if node_id not in self.graph.nodes:
            return None
        
        node_data = self.graph.nodes[node_id]
        return GraphNode(
            id=node_id,
            content=node_data.get('content', ''),
            paragraph=node_data.get('paragraph', ''),
            section=node_data.get('section'),
            number=node_data.get('number'),
            letter=node_data.get('letter'),
            point=node_data.get('point'),
            law_source=node_data.get('law_source', 'unknown'),
            metadata=node_data.get('metadata', {})
        )
    
    def get_neighbors(self, node_id: str, 
                     relation_types: Optional[List[RelationType]] = None,
                     include_inverse: bool = True,
                     law_sources: Optional[List[str]] = None) -> List[Tuple[GraphNode, GraphEdge]]:
        """Get neighboring nodes with relation information, optionally filtered by law source"""
        if node_id not in self.graph.nodes:
            return []
        
        neighbors = []
        
        # Get outgoing edges
        for neighbor in self.graph.successors(node_id):
            neighbor_node = self.get_node(neighbor)
            if not neighbor_node:
                continue
                
            # Filter by law source if specified
            if law_sources and neighbor_node.law_source not in law_sources:
                continue
            
            for edge_key, edge_data in self.graph[node_id][neighbor].items():
                relation_type = RelationType(edge_data['relation_type'])
                
                if relation_types is None or relation_type in relation_types:
                    edge = GraphEdge(
                        from_node=node_id,
                        to_node=neighbor,
                        relation_type=relation_type,
                        strength=edge_data.get('strength', 1.0),
                        description=edge_data.get('description')
                    )
                    neighbors.append((neighbor_node, edge))
        
        # Get incoming edges if include_inverse is True
        if include_inverse:
            for predecessor in self.graph.predecessors(node_id):
                pred_node = self.get_node(predecessor)
                if not pred_node:
                    continue
                    
                # Filter by law source if specified
                if law_sources and pred_node.law_source not in law_sources:
                    continue
                
                for edge_key, edge_data in self.graph[predecessor][node_id].items():
                    relation_type = RelationType(edge_data['relation_type'])
                    
                    if relation_types is None or relation_type in relation_types:
                        edge = GraphEdge(
                            from_node=predecessor,
                            to_node=node_id,
                            relation_type=relation_type,
                            strength=edge_data.get('strength', 1.0),
                            description=edge_data.get('description')
                        )
                        neighbors.append((pred_node, edge))
        
        return neighbors
    
    def find_cross_law_relations(self, law1: str, law2: str) -> List[Tuple[GraphNode, GraphNode, GraphEdge]]:
        """Find relations between two different laws"""
        cross_relations = []
        
        for from_node, to_node, edge_data in self.graph.edges(data=True):
            from_node_obj = self.get_node(from_node)
            to_node_obj = self.get_node(to_node)
            
            if (from_node_obj and to_node_obj and 
                from_node_obj.law_source == law1.lower() and 
                to_node_obj.law_source == law2.lower()):
                
                edge = GraphEdge(
                    from_node=from_node,
                    to_node=to_node,
                    relation_type=RelationType(edge_data['relation_type']),
                    strength=edge_data.get('strength', 1.0),
                    description=edge_data.get('description')
                )
                cross_relations.append((from_node_obj, to_node_obj, edge))
        
        return cross_relations
    
    def find_path(self, start_node: str, end_node: str, 
                 max_hops: int = 3,
                 allowed_laws: Optional[List[str]] = None) -> List[List[GraphEdge]]:
        """Find paths between nodes for multihop reasoning, optionally constrained by laws"""
        if start_node not in self.graph.nodes or end_node not in self.graph.nodes:
            return []
        
        paths = []
        
        try:
            # Create subgraph if law filtering is requested
            if allowed_laws:
                filtered_nodes = []
                for node_id in self.graph.nodes():
                    node = self.get_node(node_id)
                    if node and node.law_source in [law.lower() for law in allowed_laws]:
                        filtered_nodes.append(node_id)
                
                subgraph = self.graph.subgraph(filtered_nodes)
            else:
                subgraph = self.graph
            
            # Use NetworkX to find all simple paths within max_hops
            for path_nodes in nx.all_simple_paths(
                subgraph, start_node, end_node, cutoff=max_hops
            ):
                if len(path_nodes) <= max_hops + 1:
                    # Convert node path to edge path
                    edge_path = []
                    for i in range(len(path_nodes) - 1):
                        from_node = path_nodes[i]
                        to_node = path_nodes[i + 1]
                        
                        # Get the edge with highest strength if multiple exist
                        best_edge = None
                        best_strength = 0
                        
                        for edge_key, edge_data in subgraph[from_node][to_node].items():
                            if edge_data.get('strength', 1.0) > best_strength:
                                best_strength = edge_data.get('strength', 1.0)
                                best_edge = GraphEdge(
                                    from_node=from_node,
                                    to_node=to_node,
                                    relation_type=RelationType(edge_data['relation_type']),
                                    strength=best_strength,
                                    description=edge_data.get('description')
                                )
                        
                        if best_edge:
                            edge_path.append(best_edge)
                    
                    if edge_path:
                        paths.append(edge_path)
        
        except Exception as e:
            logger.error(f"❌ Error finding path from {start_node} to {end_node}: {e}")
        
        return paths
    
    def semantic_search(self, query: str, top_k: int = 5, 
                       law_sources: Optional[List[str]] = None) -> List[GraphNode]:
        """Semantic search across nodes, optionally filtered by law source"""
        if not self.embeddings_model or not self.node_embeddings:
            logger.warning("⚠️ No embeddings available for semantic search")
            return []
        
        try:
            # Generate query embedding
            query_embedding = self.embeddings_model.encode(query)
            
            # Calculate similarities
            similarities = []
            for node_id, node_embedding in self.node_embeddings.items():
                node = self.get_node(node_id)
                
                # Filter by law source if specified
                if law_sources and node and node.law_source not in [law.lower() for law in law_sources]:
                    continue
                
                similarity = cosine_similarity(
                    query_embedding.reshape(1, -1),
                    node_embedding.reshape(1, -1)
                )[0][0]
                similarities.append((node_id, similarity))
            
            # Sort by similarity and return top_k
            similarities.sort(key=lambda x: x[1], reverse=True)
            
            results = []
            for node_id, similarity in similarities[:top_k]:
                node = self.get_node(node_id)
                if node:
                    node.metadata = node.metadata or {}
                    node.metadata['similarity_score'] = similarity
                    results.append(node)
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Semantic search failed: {e}")
            return []
    
    def relation_search(self, node_id: str, 
                       relation_type: RelationType,
                       depth: int = 1,
                       law_sources: Optional[List[str]] = None) -> List[GraphNode]:
        """Search for nodes connected by specific relation type"""
        if node_id not in self.graph.nodes:
            return []
        
        found_nodes = []
        visited = set()
        
        def dfs_search(current_node: str, current_depth: int):
            if current_depth > depth or current_node in visited:
                return
            
            visited.add(current_node)
            
            for neighbor_node, edge in self.get_neighbors(
                current_node, 
                relation_types=[relation_type],
                law_sources=law_sources
            ):
                if neighbor_node.id not in visited:
                    found_nodes.append(neighbor_node)
                    if current_depth < depth:
                        dfs_search(neighbor_node.id, current_depth + 1)
        
        dfs_search(node_id, 0)
        return found_nodes
    
    def get_law_statistics(self, law_source: str) -> Dict[str, Any]:
        """Get statistics for a specific law"""
        law_nodes = []
        law_edges = []
        
        for node_id in self.graph.nodes():
            node = self.get_node(node_id)
            if node and node.law_source == law_source.lower():
                law_nodes.append(node)
        
        for from_node, to_node, edge_data in self.graph.edges(data=True):
            from_node_obj = self.get_node(from_node)
            to_node_obj = self.get_node(to_node)
            
            if (from_node_obj and to_node_obj and 
                (from_node_obj.law_source == law_source.lower() or 
                 to_node_obj.law_source == law_source.lower())):
                law_edges.append(edge_data)
        
        # Relation type distribution for this law
        relation_counts = {}
        for edge_data in law_edges:
            rel_type = edge_data['relation_type']
            relation_counts[rel_type] = relation_counts.get(rel_type, 0) + 1
        
        return {
            'law_source': law_source,
            'nodes': len(law_nodes),
            'edges': len(law_edges),
            'relation_distribution': relation_counts,
            'paragraphs': len(set(node.paragraph for node in law_nodes if node.paragraph))
        }
    
    def get_subgraph(self, center_node: str, radius: int = 2,
                    law_sources: Optional[List[str]] = None) -> 'LegalGraph':
        """Extract subgraph around a center node, optionally filtered by law sources"""
        if center_node not in self.graph.nodes:
            return LegalGraph(f"{self.version}_subgraph")
        
        # Find all nodes within radius
        nodes_to_include = set([center_node])
        
        for i in range(radius):
            current_layer = set(nodes_to_include)
            for node in current_layer:
                # Add neighbors with law filtering
                for neighbor_node, _ in self.get_neighbors(
                    node, 
                    law_sources=law_sources
                ):
                    nodes_to_include.add(neighbor_node.id)
        
        # Create subgraph
        subgraph = LegalGraph(f"{self.version}_subgraph_{center_node}")
        
        # Add nodes
        for node_id in nodes_to_include:
            node = self.get_node(node_id)
            if node:
                subgraph.add_node(node)
        
        # Add edges
        for from_node in nodes_to_include:
            for to_node in nodes_to_include:
                if to_node in self.graph[from_node]:
                    for edge_key, edge_data in self.graph[from_node][to_node].items():
                        edge = GraphEdge(
                            from_node=from_node,
                            to_node=to_node,
                            relation_type=RelationType(edge_data['relation_type']),
                            strength=edge_data.get('strength', 1.0),
                            description=edge_data.get('description')
                        )
                        subgraph.add_edge(edge)
        
        return subgraph
    
    def validate_integrity(self) -> Dict[str, Any]:
        """Validate graph integrity and return diagnostics"""
        diagnostics = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'node_count': self.graph.number_of_nodes(),
            'edge_count': self.graph.number_of_edges(),
            'isolated_nodes': list(nx.isolates(self.graph)),
            'strongly_connected_components': nx.number_strongly_connected_components(self.graph),
            'supported_laws': list(self.supported_laws)
        }
        
        # Check for orphaned nodes
        if diagnostics['isolated_nodes']:
            diagnostics['warnings'].append(f"Found {len(diagnostics['isolated_nodes'])} isolated nodes")
        
        # Check for missing required fields
        for node_id in self.graph.nodes():
            node_data = self.graph.nodes[node_id]
            required_fields = ['content', 'paragraph']
            
            for field in required_fields:
                if field not in node_data or not node_data[field]:
                    diagnostics['errors'].append(f"Node {node_id} missing required field: {field}")
                    diagnostics['valid'] = False
        
        # Check for invalid relation types
        for _, _, edge_data in self.graph.edges(data=True):
            try:
                RelationType(edge_data['relation_type'])
            except ValueError:
                diagnostics['errors'].append(f"Invalid relation type: {edge_data['relation_type']}")
                diagnostics['valid'] = False
        
        return diagnostics
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive graph statistics"""
        stats = {
            'version': self.version,
            'nodes': self.graph.number_of_nodes(),
            'edges': self.graph.number_of_edges(),
            'density': nx.density(self.graph),
            'average_degree': sum(dict(self.graph.degree()).values()) / self.graph.number_of_nodes() if self.graph.number_of_nodes() > 0 else 0,
            'strongly_connected_components': nx.number_strongly_connected_components(self.graph),
            'weakly_connected_components': nx.number_weakly_connected_components(self.graph),
            'supported_laws': list(self.supported_laws)
        }
        
        # Relation type distribution
        relation_counts = {}
        for _, _, edge_data in self.graph.edges(data=True):
            rel_type = edge_data['relation_type']
            relation_counts[rel_type] = relation_counts.get(rel_type, 0) + 1
        
        stats['relation_distribution'] = relation_counts
        
        # Top connected nodes
        degree_centrality = nx.degree_centrality(self.graph)
        top_nodes = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
        stats['top_connected_nodes'] = [(node, score) for node, score in top_nodes]
        
        # Per-law statistics
        law_stats = {}
        for law in self.supported_laws:
            law_stats[law] = self.get_law_statistics(law)
        stats['per_law_statistics'] = law_stats
        
        return stats
    
    def save_to_file(self, filepath: str) -> bool:
        """Save graph to pickle file"""
        try:
            graph_data = {
                'version': self.version,
                'graph': self.graph,
                'node_embeddings': self.node_embeddings,
                'schema': self._schema,
                'supported_laws': self.supported_laws
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(graph_data, f, protocol=pickle.HIGHEST_PROTOCOL)
            
            logger.info(f"✅ Saved multi-law graph to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to save graph to {filepath}: {e}")
            return False
    
    @classmethod
    def load_from_file(cls, filepath: str) -> 'LegalGraph':
        """Load graph from pickle file"""
        try:
            with open(filepath, 'rb') as f:
                graph_data = pickle.load(f)
            
            instance = cls(graph_data['version'])
            instance.graph = graph_data['graph']
            instance.node_embeddings = graph_data.get('node_embeddings', {})
            instance._schema = graph_data.get('schema')
            instance.supported_laws = graph_data.get('supported_laws', set())
            
            logger.info(f"✅ Loaded multi-law graph from {filepath}")
            return instance
            
        except Exception as e:
            logger.error(f"❌ Failed to load graph from {filepath}: {e}")
            raise
    
    def add_law_from_analysis(self, law_name: str, analysis_data: Dict[str, Any]) -> bool:
        """Add a complete law to the graph from structured analysis data"""
        logger.info(f"🏗️ Adding {law_name} to multi-law graph...")
        
        try:
            # Register law source
            self.add_law_source(law_name)
            
            # Add nodes from analysis
            if 'nodes' in analysis_data:
                for node_data in analysis_data['nodes']:
                    node = GraphNode(
                        id=node_data['id'],
                        content=node_data['content'],
                        paragraph=node_data.get('paragraph', ''),
                        section=node_data.get('section'),
                        number=node_data.get('number'),
                        letter=node_data.get('letter'),
                        point=node_data.get('point'),
                        law_source=law_name.lower(),
                        metadata=node_data.get('metadata', {})
                    )
                    self.add_node(node)
            
            # Add relations from analysis
            if 'relations' in analysis_data:
                for relation_data in analysis_data['relations']:
                    edge = GraphEdge(
                        from_node=relation_data['from_node'],
                        to_node=relation_data['to_node'],
                        relation_type=RelationType(relation_data['relation_type']),
                        strength=relation_data.get('strength', 1.0),
                        description=relation_data.get('description', '')
                    )
                    self.add_edge(edge)
            
            stats = self.get_law_statistics(law_name)
            logger.info(f"✅ Added {law_name}: {stats['nodes']} nodes, {stats['edges']} edges")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to add {law_name}: {e}")
            return False
    
    def build_ligningsloven_graph(self) -> bool:
        """Build a basic Ligningsloven graph structure for testing"""
        try:
            logger.info("🏗️ Building basic Ligningsloven graph structure...")
            
            # Add Ligningsloven as supported law
            self.add_law_source("ligningsloven")
            
            # Add basic test nodes
            node1 = GraphNode(
                id="LGL § 2",
                content="Definition af interesseforbindelse mellem parter i skattemæssig sammenhæng",
                paragraph="§ 2",
                law_source="ligningsloven",
                metadata={'similarity_score': 1.0}
            )
            
            node2 = GraphNode(
                id="LGL § 16",
                content="Personalegoder og naturalieydelser beskatning",
                paragraph="§ 16", 
                law_source="ligningsloven",
                metadata={'similarity_score': 0.9}
            )
            
            # Add nodes
            self.add_node(node1)
            self.add_node(node2)
            
            # Add basic relation
            edge = GraphEdge(
                from_node="LGL § 2",
                to_node="LGL § 16",
                relation_type=RelationType.BETINGELSE,
                strength=1.0,
                description="Interesseforbindelse påvirker personalegoder"
            )
            self.add_edge(edge)
            
            logger.info("✅ Basic Ligningsloven graph structure built successfully")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to build Ligningsloven graph: {e}")
            return False 