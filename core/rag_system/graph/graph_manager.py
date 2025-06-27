#!/usr/bin/env python3
"""
Graph Manager for Hot-Swappable Legal Graphs
Handles loading, validation, and switching between graph versions
"""

import os
import logging
import threading
from typing import Dict, Optional, Any, List
from datetime import datetime

from .graph_interface import GraphInterface, GraphSchema, GraphVersionStatus
from .legal_graph import LegalGraph

logger = logging.getLogger(__name__)


class GraphManager:
    """Thread-safe manager for hot-swappable graph instances"""
    
    def __init__(self, graphs_directory: str = "data/graphs"):
        self.graphs_directory = graphs_directory
        self.graphs: Dict[str, GraphInterface] = {}
        self.graph_status: Dict[str, GraphVersionStatus] = {}
        self.active_graph: Optional[str] = None
        self.base_schema: Optional[GraphSchema] = None
        self.lock = threading.RLock()  # Thread-safe operations
        
        # Ensure graphs directory exists
        os.makedirs(graphs_directory, exist_ok=True)
        
        logger.info(f"🔧 GraphManager initialized with directory: {graphs_directory}")
    
    def register_graph(self, version_id: str, graph: GraphInterface, 
                      validate: bool = True) -> bool:
        """Register a new graph version with validation"""
        with self.lock:
            try:
                logger.info(f"📝 Registering graph version: {version_id}")
                
                if validate:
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
                        logger.error(f"❌ Graph {version_id} failed integrity check")
                        for error in integrity.get('errors', []):
                            logger.error(f"   - {error}")
                        return False
                    
                    # Log warnings
                    for warning in integrity.get('warnings', []):
                        logger.warning(f"⚠️ Graph {version_id}: {warning}")
                
                # Register graph
                self.graphs[version_id] = graph
                self.graph_status[version_id] = GraphVersionStatus.STANDBY
                
                # Auto-activate if first graph
                if len(self.graphs) == 1:
                    self.activate_graph(version_id)
                
                stats = graph.get_statistics()
                logger.info(f"✅ Graph {version_id} registered: {stats['nodes']} nodes, {stats['edges']} edges")
                return True
                
            except Exception as e:
                logger.error(f"❌ Failed to register graph {version_id}: {e}")
                return False
    
    def activate_graph(self, version_id: str) -> bool:
        """Hot-swap to activate a different graph version"""
        with self.lock:
            if version_id not in self.graphs:
                logger.error(f"❌ Graph {version_id} not found")
                return False
            
            if self.graph_status[version_id] not in [GraphVersionStatus.STANDBY, GraphVersionStatus.ACTIVE]:
                logger.error(f"❌ Graph {version_id} not available for activation (status: {self.graph_status[version_id]})")
                return False
            
            try:
                # Mark old graph as standby
                if self.active_graph and self.active_graph != version_id:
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
        """Get currently active graph (thread-safe)"""
        with self.lock:
            if self.active_graph and self.active_graph in self.graphs:
                return self.graphs[self.active_graph]
            return None
    
    def load_graph_from_file(self, filepath: str, version_id: str,
                           auto_activate: bool = False) -> bool:
        """Load graph from file and optionally activate it"""
        with self.lock:
            try:
                logger.info(f"📂 Loading graph {version_id} from {filepath}")
                
                # Set status to loading
                self.graph_status[version_id] = GraphVersionStatus.LOADING
                
                # Validate file exists
                if not os.path.exists(filepath):
                    logger.error(f"❌ Graph file not found: {filepath}")
                    self.graph_status[version_id] = GraphVersionStatus.ERROR
                    return False
                
                # Load graph
                graph = LegalGraph.load_from_file(filepath)
                
                # Register graph
                if self.register_graph(version_id, graph, validate=True):
                    if auto_activate:
                        return self.activate_graph(version_id)
                    return True
                else:
                    self.graph_status[version_id] = GraphVersionStatus.ERROR
                    return False
                    
            except Exception as e:
                logger.error(f"❌ Failed to load graph {version_id} from {filepath}: {e}")
                self.graph_status[version_id] = GraphVersionStatus.ERROR
                return False
    
    def save_graph_to_file(self, version_id: str, filepath: Optional[str] = None) -> bool:
        """Save graph to file"""
        with self.lock:
            if version_id not in self.graphs:
                logger.error(f"❌ Graph {version_id} not found")
                return False
            
            if filepath is None:
                filepath = os.path.join(self.graphs_directory, f"{version_id}.pkl")
            
            try:
                success = self.graphs[version_id].save_to_file(filepath)
                if success:
                    logger.info(f"💾 Saved graph {version_id} to {filepath}")
                return success
                
            except Exception as e:
                logger.error(f"❌ Failed to save graph {version_id}: {e}")
                return False
    
    def create_new_graph(self, version_id: str, auto_activate: bool = True) -> bool:
        """Create a new empty legal graph"""
        with self.lock:
            try:
                logger.info(f"🆕 Creating new graph: {version_id}")
                
                # Create new legal graph
                graph = LegalGraph(version=version_id)
                
                # Build basic structure
                if graph.build_ligningsloven_graph():
                    if self.register_graph(version_id, graph, validate=True):
                        if auto_activate:
                            return self.activate_graph(version_id)
                        return True
                
                return False
                
            except Exception as e:
                logger.error(f"❌ Failed to create new graph {version_id}: {e}")
                return False
    
    def remove_graph(self, version_id: str, force: bool = False) -> bool:
        """Remove a graph version"""
        with self.lock:
            if version_id not in self.graphs:
                logger.warning(f"⚠️ Graph {version_id} not found for removal")
                return True
            
            # Prevent removal of active graph unless forced
            if version_id == self.active_graph and not force:
                logger.error(f"❌ Cannot remove active graph {version_id} (use force=True)")
                return False
            
            try:
                # If removing active graph, activate another one
                if version_id == self.active_graph:
                    self.active_graph = None
                    # Try to activate another graph
                    for other_id, status in self.graph_status.items():
                        if other_id != version_id and status == GraphVersionStatus.STANDBY:
                            self.activate_graph(other_id)
                            break
                
                # Remove graph
                del self.graphs[version_id]
                del self.graph_status[version_id]
                
                logger.info(f"🗑️ Removed graph {version_id}")
                return True
                
            except Exception as e:
                logger.error(f"❌ Failed to remove graph {version_id}: {e}")
                return False
    
    def list_graphs(self) -> Dict[str, Dict[str, Any]]:
        """List all registered graphs with their status and stats"""
        with self.lock:
            result = {}
            
            for version_id, graph in self.graphs.items():
                status = self.graph_status[version_id]
                stats = graph.get_statistics() if status == GraphVersionStatus.ACTIVE else {}
                
                result[version_id] = {
                    'status': status.value,
                    'active': version_id == self.active_graph,
                    'statistics': stats
                }
            
            return result
    
    def cleanup_deprecated(self) -> int:
        """Remove deprecated graph versions"""
        with self.lock:
            to_remove = []
            
            for version_id, status in self.graph_status.items():
                if status == GraphVersionStatus.DEPRECATED:
                    to_remove.append(version_id)
            
            cleaned = 0
            for version_id in to_remove:
                if self.remove_graph(version_id, force=True):
                    cleaned += 1
            
            if cleaned > 0:
                logger.info(f"🧹 Cleaned up {cleaned} deprecated graph versions")
            
            return cleaned
    
    def mark_deprecated(self, version_id: str) -> bool:
        """Mark a graph version as deprecated"""
        with self.lock:
            if version_id not in self.graphs:
                return False
            
            if version_id == self.active_graph:
                logger.error(f"❌ Cannot deprecate active graph {version_id}")
                return False
            
            self.graph_status[version_id] = GraphVersionStatus.DEPRECATED
            logger.info(f"📛 Marked graph {version_id} as deprecated")
            return True
    
    def get_graph_info(self, version_id: str) -> Optional[Dict[str, Any]]:
        """Get detailed information about a specific graph"""
        with self.lock:
            if version_id not in self.graphs:
                return None
            
            graph = self.graphs[version_id]
            status = self.graph_status[version_id]
            
            info = {
                'version_id': version_id,
                'status': status.value,
                'active': version_id == self.active_graph,
                'statistics': graph.get_statistics(),
                'schema': {
                    'version': graph.get_schema().version,
                    'node_types': list(graph.get_schema().node_types),
                    'relation_types': [rt.value for rt in graph.get_schema().relation_types],
                    'required_fields': list(graph.get_schema().required_fields)
                }
            }
            
            # Add integrity check
            integrity = graph.validate_integrity()
            info['integrity'] = integrity
            
            return info
    
    def get_status_report(self) -> Dict[str, Any]:
        """Get comprehensive status report"""
        with self.lock:
            active_graph = self.get_active_graph()
            
            return {
                'manager_info': {
                    'graphs_directory': self.graphs_directory,
                    'total_graphs': len(self.graphs),
                    'active_graph': self.active_graph,
                    'base_schema_version': self.base_schema.version if self.base_schema else None
                },
                'graphs': self.list_graphs(),
                'active_graph_stats': active_graph.get_statistics() if active_graph else None,
                'timestamp': datetime.now().isoformat()
            }
    
    def health_check(self) -> Dict[str, Any]:
        """Perform health check on all graphs"""
        with self.lock:
            health = {
                'healthy': True,
                'issues': [],
                'graphs_checked': 0,
                'graphs_healthy': 0
            }
            
            for version_id, graph in self.graphs.items():
                health['graphs_checked'] += 1
                
                try:
                    integrity = graph.validate_integrity()
                    if integrity['valid']:
                        health['graphs_healthy'] += 1
                    else:
                        health['healthy'] = False
                        health['issues'].append({
                            'graph': version_id,
                            'type': 'integrity',
                            'errors': integrity['errors']
                        })
                        
                except Exception as e:
                    health['healthy'] = False
                    health['issues'].append({
                        'graph': version_id,
                        'type': 'exception',
                        'error': str(e)
                    })
            
            return health 