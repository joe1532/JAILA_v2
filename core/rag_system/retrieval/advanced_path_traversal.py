#!/usr/bin/env python3
"""
Advanced Path Traversal - Phase 8 Step 2 Implementation
Implements 3+ hop reasoning with complex path analysis between legal entities
"""

from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass
from enum import Enum
import json
import logging
import time
from collections import defaultdict, deque

# Import existing components
from core.retrieval.multi_domain_graph_retriever import (
    MultiDomainGraphRetriever, CrossLawRelation, CrossLawRelationType, MultiDomainSearchResult
)
from core.retrieval.unified_graph_retriever import GraphSearchResult

logger = logging.getLogger(__name__)

class PathType(Enum):
    """Types of reasoning paths"""
    DIRECT = "DIRECT"                    # Direct 1-hop relation
    SEQUENTIAL = "SEQUENTIAL"            # Sequential multi-hop (A→B→C)
    CONVERGENT = "CONVERGENT"            # Multiple paths to same target
    DIVERGENT = "DIVERGENT"              # One source to multiple targets
    CROSS_DOMAIN = "CROSS_DOMAIN"        # Paths crossing law boundaries
    CIRCULAR = "CIRCULAR"                # Circular references (A→B→A)

@dataclass
class PathNode:
    """Represents a node in a reasoning path"""
    entity_id: str
    domain: str
    entity_type: str
    centrality_score: float
    relations_in: List[str]
    relations_out: List[str]

@dataclass
class ReasoningPath:
    """Represents a complete reasoning path between entities"""
    path_id: str
    path_type: PathType
    nodes: List[PathNode]
    relations: List[str]
    relation_types: List[str]
    total_strength: float
    confidence_score: float
    legal_explanation: str
    cross_domain_hops: int
    total_hops: int

@dataclass
class PathAnalysisResult:
    """Result of advanced path analysis"""
    query: str
    source_entities: List[str]
    target_entities: List[str]
    discovered_paths: List[ReasoningPath]
    path_statistics: Dict[str, Any]
    recommendations: List[str]
    execution_time: float

class AdvancedPathTraversal:
    """
    Phase 8 Step 2: Advanced Path Traversal
    
    Implements sophisticated path finding and analysis:
    - 3+ hop reasoning chains
    - Cross-domain path discovery
    - Path strength calculation
    - Circular reference detection
    - Path optimization and ranking
    """
    
    def __init__(self, multi_domain_retriever: MultiDomainGraphRetriever, verbose: bool = False):
        self.multi_domain_retriever = multi_domain_retriever
        self.verbose = verbose
        
        # Path analysis configuration
        self.max_hops = 5
        self.min_path_strength = 0.3
        self.max_paths_per_query = 10
        
        # Caching for performance
        self.path_cache: Dict[str, List[ReasoningPath]] = {}
        self.entity_cache: Dict[str, PathNode] = {}
        
        if self.verbose:
            logger.info("🛤️ Advanced Path Traversal initialized")
    
    def analyze_paths(self, query: str, source_entities: Optional[List[str]] = None,
                     target_entities: Optional[List[str]] = None,
                     max_hops: int = 3) -> PathAnalysisResult:
        """
        Main path analysis method
        
        Args:
            query: Original query for context
            source_entities: Starting entities (auto-detected if None)
            target_entities: Target entities (auto-detected if None)
            max_hops: Maximum number of hops to traverse
            
        Returns:
            PathAnalysisResult with discovered paths and analysis
        """
        if self.verbose:
            logger.info(f"🛤️ Advanced Path Analysis: '{query}' (max_hops={max_hops})")
        
        start_time = time.time()
        
        try:
            # Step 1: Entity detection and preparation
            if not source_entities or not target_entities:
                detected_entities = self._detect_entities_from_query(query)
                source_entities = source_entities or detected_entities.get('sources', [])
                target_entities = target_entities or detected_entities.get('targets', [])
            
            # Step 2: Multi-hop path discovery
            discovered_paths = self._discover_paths(source_entities, target_entities, max_hops)
            
            # Step 3: Path analysis and classification
            analyzed_paths = self._analyze_and_classify_paths(discovered_paths, query)
            
            # Step 4: Path optimization and ranking
            optimized_paths = self._optimize_and_rank_paths(analyzed_paths, query)
            
            # Step 5: Generate statistics and recommendations
            statistics = self._generate_path_statistics(optimized_paths)
            recommendations = self._generate_recommendations(optimized_paths, query)
            
            execution_time = time.time() - start_time
            
            result = PathAnalysisResult(
                query=query,
                source_entities=source_entities,
                target_entities=target_entities,
                discovered_paths=optimized_paths,
                path_statistics=statistics,
                recommendations=recommendations,
                execution_time=execution_time
            )
            
            if self.verbose:
                logger.info(f"✅ Path Analysis completed: {len(optimized_paths)} paths in {execution_time:.2f}s")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Path analysis failed: {e}")
            return PathAnalysisResult(
                query=query,
                source_entities=source_entities or [],
                target_entities=target_entities or [],
                discovered_paths=[],
                path_statistics={},
                recommendations=[],
                execution_time=time.time() - start_time
            )
    
    def _detect_entities_from_query(self, query: str) -> Dict[str, List[str]]:
        """Detect source and target entities from query"""
        # Use multi-domain retriever to find relevant entities
        search_results = self.multi_domain_retriever.multi_domain_search(query, max_results=10)
        
        entities = {
            'sources': [],
            'targets': []
        }
        
        # Extract entities from search results
        for result in search_results:
            entity_id = result.primary_result.chunk_id
            if entity_id not in entities['sources']:
                entities['sources'].append(entity_id)
        
        # For now, use same entities as both sources and targets
        # In advanced implementation, this would use query analysis to distinguish
        entities['targets'] = entities['sources'].copy()
        
        return entities
    
    def _discover_paths(self, source_entities: List[str], target_entities: List[str], 
                       max_hops: int) -> List[ReasoningPath]:
        """Discover all possible paths between source and target entities"""
        discovered_paths = []
        
        for source in source_entities:
            for target in target_entities:
                if source == target:
                    continue
                
                # Find paths using breadth-first search
                paths = self._find_paths_bfs(source, target, max_hops)
                discovered_paths.extend(paths)
        
        return discovered_paths
    
    def _find_paths_bfs(self, source: str, target: str, max_hops: int) -> List[ReasoningPath]:
        """Find paths using breadth-first search"""
        paths = []
        
        # BFS queue: (current_entity, path_nodes, path_relations, hop_count)
        queue = deque([(source, [source], [], 0)])
        visited_paths = set()
        
        while queue and len(paths) < self.max_paths_per_query:
            current_entity, path_nodes, path_relations, hop_count = queue.popleft()
            
            # Check if we've reached the target
            if current_entity == target and hop_count > 0:
                path = self._create_reasoning_path(path_nodes, path_relations, hop_count)
                if path and path.total_strength >= self.min_path_strength:
                    paths.append(path)
                continue
            
            # Continue searching if we haven't exceeded max hops
            if hop_count < max_hops:
                # Get related entities (this would use actual graph data)
                related_entities = self._get_related_entities(current_entity)
                
                for related_entity, relation_type in related_entities:
                    new_path_nodes = path_nodes + [related_entity]
                    new_path_relations = path_relations + [relation_type]
                    
                    # Avoid cycles (except for circular reference detection)
                    path_key = "→".join(new_path_nodes)
                    if path_key not in visited_paths:
                        visited_paths.add(path_key)
                        queue.append((related_entity, new_path_nodes, new_path_relations, hop_count + 1))
        
        return paths
    
    def _get_related_entities(self, entity_id: str) -> List[Tuple[str, str]]:
        """Get entities related to the given entity"""
        # This is a simplified implementation
        # In production, this would query the actual graph database
        
        # Mock related entities for demonstration
        mock_relations = {
            "§33A": [("§1", "COORDINATION"), ("§16A", "REFERENCE")],
            "§1": [("§33A", "COORDINATION"), ("§2", "REFERENCE")],
            "§16A": [("§33A", "REFERENCE"), ("§65", "COORDINATION")],
            "§2": [("§1", "REFERENCE"), ("§16", "COORDINATION")],
            "§65": [("§16A", "COORDINATION")]
        }
        
        return mock_relations.get(entity_id, [])
    
    def _create_reasoning_path(self, path_nodes: List[str], path_relations: List[str], 
                             hop_count: int) -> Optional[ReasoningPath]:
        """Create a ReasoningPath object from path data"""
        if len(path_nodes) < 2:
            return None
        
        # Create PathNode objects (simplified)
        nodes = []
        for node_id in path_nodes:
            node = PathNode(
                entity_id=node_id,
                domain=self._get_entity_domain(node_id),
                entity_type="paragraph",  # Simplified
                centrality_score=0.5,    # Would be calculated from graph data
                relations_in=[],
                relations_out=[]
            )
            nodes.append(node)
        
        # Calculate path strength
        total_strength = self._calculate_path_strength(path_relations)
        
        # Determine path type
        path_type = self._determine_path_type(nodes, path_relations)
        
        # Count cross-domain hops
        cross_domain_hops = self._count_cross_domain_hops(nodes)
        
        path = ReasoningPath(
            path_id=f"path_{hash('→'.join(path_nodes))}",
            path_type=path_type,
            nodes=nodes,
            relations=path_relations,
            relation_types=path_relations,  # Simplified
            total_strength=total_strength,
            confidence_score=total_strength * 0.8,  # Simplified calculation
            legal_explanation=self._generate_path_explanation(nodes, path_relations),
            cross_domain_hops=cross_domain_hops,
            total_hops=hop_count
        )
        
        return path
    
    def _get_entity_domain(self, entity_id: str) -> str:
        """Get the domain (law) for an entity"""
        # Simplified domain detection
        if "§" in entity_id:
            # This would use actual graph data to determine domain
            return "ligningsloven"  # Default for demo
        return "unknown"
    
    def _calculate_path_strength(self, path_relations: List[str]) -> float:
        """Calculate the overall strength of a path"""
        if not path_relations:
            return 0.0
        
        # Relation strength weights
        relation_weights = {
            "COORDINATION": 0.9,
            "REFERENCE": 0.7,
            "DEPENDENCY": 0.8,
            "COMPLEMENT": 0.6,
            "CONFLICT": 0.5
        }
        
        total_strength = 1.0
        for relation in path_relations:
            weight = relation_weights.get(relation, 0.5)
            total_strength *= weight
        
        return total_strength
    
    def _determine_path_type(self, nodes: List[PathNode], relations: List[str]) -> PathType:
        """Determine the type of reasoning path"""
        if len(nodes) == 2:
            return PathType.DIRECT
        
        # Check for cross-domain paths
        domains = set(node.domain for node in nodes)
        if len(domains) > 1:
            return PathType.CROSS_DOMAIN
        
        # Check for circular references
        entity_ids = [node.entity_id for node in nodes]
        if len(set(entity_ids)) < len(entity_ids):
            return PathType.CIRCULAR
        
        return PathType.SEQUENTIAL
    
    def _count_cross_domain_hops(self, nodes: List[PathNode]) -> int:
        """Count the number of cross-domain hops in the path"""
        cross_domain_hops = 0
        for i in range(1, len(nodes)):
            if nodes[i-1].domain != nodes[i].domain:
                cross_domain_hops += 1
        return cross_domain_hops
    
    def _generate_path_explanation(self, nodes: List[PathNode], relations: List[str]) -> str:
        """Generate a legal explanation for the path"""
        if len(nodes) < 2:
            return "Invalid path"
        
        explanation_parts = []
        for i in range(len(relations)):
            source = nodes[i].entity_id
            target = nodes[i+1].entity_id
            relation = relations[i]
            
            explanation_parts.append(f"{source} {relation.lower()} {target}")
        
        return " → ".join(explanation_parts)
    
    def _analyze_and_classify_paths(self, paths: List[ReasoningPath], query: str) -> List[ReasoningPath]:
        """Analyze and classify discovered paths"""
        # For now, return paths as-is
        # Advanced implementation would add more sophisticated analysis
        return paths
    
    def _optimize_and_rank_paths(self, paths: List[ReasoningPath], query: str) -> List[ReasoningPath]:
        """Optimize and rank paths by relevance and strength"""
        # Sort by confidence score (descending)
        return sorted(paths, key=lambda p: p.confidence_score, reverse=True)
    
    def _generate_path_statistics(self, paths: List[ReasoningPath]) -> Dict[str, Any]:
        """Generate statistics about discovered paths"""
        if not paths:
            return {}
        
        path_types = defaultdict(int)
        hop_counts = defaultdict(int)
        cross_domain_counts = defaultdict(int)
        
        for path in paths:
            path_types[path.path_type.value] += 1
            hop_counts[path.total_hops] += 1
            cross_domain_counts[path.cross_domain_hops] += 1
        
        return {
            "total_paths": len(paths),
            "path_types": dict(path_types),
            "hop_distribution": dict(hop_counts),
            "cross_domain_distribution": dict(cross_domain_counts),
            "average_strength": sum(p.total_strength for p in paths) / len(paths),
            "average_confidence": sum(p.confidence_score for p in paths) / len(paths)
        }
    
    def _generate_recommendations(self, paths: List[ReasoningPath], query: str) -> List[str]:
        """Generate recommendations based on path analysis"""
        recommendations = []
        
        if not paths:
            recommendations.append("No reasoning paths found - consider broadening search criteria")
            return recommendations
        
        # Analyze path characteristics
        cross_domain_paths = [p for p in paths if p.cross_domain_hops > 0]
        high_confidence_paths = [p for p in paths if p.confidence_score > 0.7]
        
        if cross_domain_paths:
            recommendations.append(f"Found {len(cross_domain_paths)} cross-domain reasoning paths")
        
        if high_confidence_paths:
            recommendations.append(f"Found {len(high_confidence_paths)} high-confidence paths")
        
        if len(paths) > 5:
            recommendations.append("Multiple reasoning paths available - consider path consolidation")
        
        return recommendations
    
    def test_advanced_path_traversal(self) -> Dict[str, Any]:
        """Test advanced path traversal functionality"""
        test_results = {
            "path_discovery": False,
            "cross_domain_paths": 0,
            "test_analyses": []
        }
        
        try:
            # Test path analysis
            test_queries = [
                "§33A udlandslempelse og §1 skattepligt",
                "§16A udbytte koordination",
                "§2 transfer pricing"
            ]
            
            for query in test_queries:
                try:
                    analysis = self.analyze_paths(query, max_hops=3)
                    
                    test_results["test_analyses"].append({
                        "query": query,
                        "paths_found": len(analysis.discovered_paths),
                        "cross_domain_paths": len([p for p in analysis.discovered_paths if p.cross_domain_hops > 0]),
                        "execution_time": analysis.execution_time,
                        "status": "success"
                    })
                    
                    if analysis.discovered_paths:
                        test_results["path_discovery"] = True
                    
                    cross_domain_count = len([p for p in analysis.discovered_paths if p.cross_domain_hops > 0])
                    test_results["cross_domain_paths"] += cross_domain_count
                    
                except Exception as e:
                    test_results["test_analyses"].append({
                        "query": query,
                        "error": str(e),
                        "status": "failed"
                    })
            
            return test_results
            
        except Exception as e:
            logger.error(f"❌ Advanced path traversal test failed: {e}")
            test_results["error"] = str(e)
            return test_results 