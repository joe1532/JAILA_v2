#!/usr/bin/env python3
"""
Abstract Graph Interface for Hot-Swappable Legal Graph Retriever
Allows loading, swapping, and managing different graph versions at runtime
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Set, Tuple, Any
from enum import Enum
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


class GraphVersionStatus(Enum):
    """Status of graph version"""
    ACTIVE = "active"
    STANDBY = "standby" 
    LOADING = "loading"
    DEPRECATED = "deprecated"
    ERROR = "error"


class RelationType(Enum):
    """Legal relation types from the analysis"""
    BEREGNING = "BEREGNING"           # Calculations, percentages, limits
    BETINGELSE = "BETINGELSE"         # Conditions, activation triggers
    REFERENCE = "REFERENCE"           # References to other laws
    KOORDINATION = "KOORDINATION"     # Parallel provisions
    UNDTAGELSE = "UNDTAGELSE"         # Exceptions, deviations
    DEFINITION = "DEFINITION"         # Concept clarifications
    
    # Inverse relations
    BEREGNET_AF = "BEREGNET_AF"
    AKTIVERET_AF = "AKTIVERET_AF"
    REFERERET_AF = "REFERERET_AF"
    KOORDINERET_AF = "KOORDINERET_AF"
    UNDTAGER = "UNDTAGER"
    DEFINERET_AF = "DEFINERET_AF"


@dataclass
class GraphNode:
    """Legal paragraph node with granular structure"""
    id: str                           # e.g., "§ 16, stk. 4, 15. pkt"
    content: str                      # Full text content
    paragraph: str                    # e.g., "§ 16"
    section: Optional[str] = None     # e.g., "stk. 4"
    number: Optional[str] = None      # e.g., "nr. 1"
    letter: Optional[str] = None      # e.g., "litra a"
    point: Optional[str] = None       # e.g., "15. pkt"
    law_source: str = "ligningsloven" # Source law
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class GraphEdge:
    """Legal relation edge with bidirectional support"""
    from_node: str
    to_node: str
    relation_type: RelationType
    strength: float = 1.0             # Relation strength for ranking
    description: Optional[str] = None
    inverse_edge: Optional['GraphEdge'] = None
    
    def create_inverse(self) -> 'GraphEdge':
        """Create inverse edge with appropriate relation type"""
        inverse_mapping = {
            RelationType.BEREGNING: RelationType.BEREGNET_AF,
            RelationType.BETINGELSE: RelationType.AKTIVERET_AF,
            RelationType.REFERENCE: RelationType.REFERERET_AF,
            RelationType.KOORDINATION: RelationType.KOORDINERET_AF,
            RelationType.UNDTAGELSE: RelationType.UNDTAGER,
            RelationType.DEFINITION: RelationType.DEFINERET_AF,
            # Reverse mappings
            RelationType.BEREGNET_AF: RelationType.BEREGNING,
            RelationType.AKTIVERET_AF: RelationType.BETINGELSE,
            RelationType.REFERERET_AF: RelationType.REFERENCE,
            RelationType.KOORDINERET_AF: RelationType.KOORDINATION,
            RelationType.UNDTAGER: RelationType.UNDTAGELSE,
            RelationType.DEFINERET_AF: RelationType.DEFINITION,
        }
        
        inverse_type = inverse_mapping.get(self.relation_type, self.relation_type)
        return GraphEdge(
            from_node=self.to_node,
            to_node=self.from_node,
            relation_type=inverse_type,
            strength=self.strength,
            description=f"Inverse of: {self.description}" if self.description else None,
            inverse_edge=self
        )


@dataclass
class GraphSchema:
    """Schema validation for graph compatibility"""
    version: str
    node_types: Set[str]
    relation_types: Set[RelationType]
    required_fields: Set[str]
    
    def is_compatible(self, other: 'GraphSchema') -> bool:
        """Check if schemas are compatible for hot-swapping"""
        return (
            self.node_types == other.node_types and
            self.relation_types == other.relation_types and
            self.required_fields.issubset(other.required_fields)
        )


class GraphInterface(ABC):
    """Abstract interface for legal graph implementations"""
    
    @abstractmethod
    def get_schema(self) -> GraphSchema:
        """Get graph schema for compatibility checking"""
        pass
    
    @abstractmethod
    def get_node(self, node_id: str) -> Optional[GraphNode]:
        """Get specific node by ID"""
        pass
    
    @abstractmethod
    def get_neighbors(self, node_id: str, 
                     relation_types: Optional[List[RelationType]] = None,
                     include_inverse: bool = True) -> List[Tuple[GraphNode, GraphEdge]]:
        """Get neighboring nodes with relation information"""
        pass
    
    @abstractmethod
    def find_path(self, start_node: str, end_node: str, 
                 max_hops: int = 3) -> List[List[GraphEdge]]:
        """Find paths between nodes for multihop reasoning"""
        pass
    
    @abstractmethod
    def semantic_search(self, query: str, top_k: int = 5) -> List[GraphNode]:
        """Semantic search within graph nodes"""
        pass
    
    @abstractmethod
    def relation_search(self, node_id: str, 
                       relation_type: RelationType,
                       depth: int = 1) -> List[GraphNode]:
        """Search by relation type and depth"""
        pass
    
    @abstractmethod
    def get_subgraph(self, center_node: str, radius: int = 2) -> 'GraphInterface':
        """Extract subgraph around a center node"""
        pass
    
    @abstractmethod
    def validate_integrity(self) -> Dict[str, Any]:
        """Validate graph integrity and return diagnostics"""
        pass
    
    @abstractmethod
    def get_statistics(self) -> Dict[str, Any]:
        """Get graph statistics"""
        pass
    
    @abstractmethod
    def save_to_file(self, filepath: str) -> bool:
        """Save graph to file"""
        pass
    
    @classmethod
    @abstractmethod
    def load_from_file(cls, filepath: str) -> 'GraphInterface':
        """Load graph from file"""
        pass


class GraphManager:
    """Manager for hot-swappable graph instances"""
    
    def __init__(self):
        self.graphs: Dict[str, GraphInterface] = {}
        self.graph_status: Dict[str, GraphVersionStatus] = {}
        self.active_graph: Optional[str] = None
        self.base_schema: Optional[GraphSchema] = None
        
    def register_graph(self, version_id: str, graph: GraphInterface) -> bool:
        """Register a new graph version"""
        try:
            # Validate schema compatibility
            if self.base_schema is None:
                self.base_schema = graph.get_schema()
                logger.info(f"🔧 Base schema set from graph {version_id}")
            elif not self.base_schema.is_compatible(graph.get_schema()):
                logger.error(f"❌ Graph {version_id} incompatible with base schema")
                return False
            
            # Validate graph integrity
            integrity = graph.validate_integrity()
            if not integrity.get('valid', False):
                logger.error(f"❌ Graph {version_id} failed integrity check: {integrity}")
                return False
            
            # Register graph
            self.graphs[version_id] = graph
            self.graph_status[version_id] = GraphVersionStatus.STANDBY
            
            logger.info(f"✅ Graph {version_id} registered successfully")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to register graph {version_id}: {e}")
            return False
    
    def activate_graph(self, version_id: str) -> bool:
        """Hot-swap to activate a different graph version"""
        if version_id not in self.graphs:
            logger.error(f"❌ Graph {version_id} not found")
            return False
        
        if self.graph_status[version_id] != GraphVersionStatus.STANDBY:
            logger.error(f"❌ Graph {version_id} not in standby status")
            return False
        
        try:
            # Mark old graph as standby
            if self.active_graph:
                self.graph_status[self.active_graph] = GraphVersionStatus.STANDBY
                logger.info(f"🔄 Graph {self.active_graph} moved to standby")
            
            # Activate new graph
            self.graph_status[version_id] = GraphVersionStatus.ACTIVE
            self.active_graph = version_id
            
            logger.info(f"🚀 Graph {version_id} activated successfully")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to activate graph {version_id}: {e}")
            return False
    
    def get_active_graph(self) -> Optional[GraphInterface]:
        """Get currently active graph"""
        if self.active_graph and self.active_graph in self.graphs:
            return self.graphs[self.active_graph]
        return None
    
    def load_and_activate(self, filepath: str, version_id: str, 
                         graph_class: type) -> bool:
        """Load graph from file and activate it"""
        try:
            # Set status to loading
            self.graph_status[version_id] = GraphVersionStatus.LOADING
            
            # Load graph
            graph = graph_class.load_from_file(filepath)
            
            # Register and activate
            if self.register_graph(version_id, graph):
                return self.activate_graph(version_id)
            else:
                self.graph_status[version_id] = GraphVersionStatus.ERROR
                return False
                
        except Exception as e:
            logger.error(f"❌ Failed to load and activate graph {version_id}: {e}")
            self.graph_status[version_id] = GraphVersionStatus.ERROR
            return False
    
    def cleanup_deprecated(self) -> int:
        """Remove deprecated graph versions"""
        cleaned = 0
        to_remove = []
        
        for version_id, status in self.graph_status.items():
            if status == GraphVersionStatus.DEPRECATED:
                to_remove.append(version_id)
        
        for version_id in to_remove:
            del self.graphs[version_id]
            del self.graph_status[version_id]
            cleaned += 1
            
        logger.info(f"🧹 Cleaned up {cleaned} deprecated graph versions")
        return cleaned
    
    def get_status_report(self) -> Dict[str, Any]:
        """Get comprehensive status report"""
        active_graph = self.get_active_graph()
        
        return {
            "active_graph": self.active_graph,
            "total_graphs": len(self.graphs),
            "graph_status": dict(self.graph_status),
            "base_schema": self.base_schema.__dict__ if self.base_schema else None,
            "active_stats": active_graph.get_statistics() if active_graph else None
        } 