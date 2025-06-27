#!/usr/bin/env python3
"""
Graph Database Uploader for JAILA RAG
====================================

Upload parsed MANUAL_ANALYSIS_GRAPH.md data to Weaviate database
with proper schema for enhanced graph retrieval.

Features:
- Upload 847 legal entities with 4-level granularity
- Upload 640 bidirectional relations
- Create enhanced schema for graph retrieval
- Batch upload for performance
"""

import json
import logging
import weaviate
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import uuid
from pathlib import Path

from .manual_analysis_parser import ManualAnalysisParser, ParsedGraphData
from ..config.database_config import DatabaseConfig

logger = logging.getLogger(__name__)

@dataclass
class UploadStats:
    """Statistics for database upload"""
    entities_uploaded: int = 0
    relations_uploaded: int = 0
    batch_errors: int = 0
    total_time: float = 0.0
    success_rate: float = 0.0

class GraphDatabaseUploader:
    """
    Upload graph data to Weaviate database
    
    Handles the upload of parsed MANUAL_ANALYSIS_GRAPH.md data
    with proper schema creation and batch processing.
    """
    
    def __init__(self, database_config: Optional[DatabaseConfig] = None):
        """Initialize uploader with database configuration"""
        self.config = database_config or DatabaseConfig()
        self.client = None
        self.enhanced_schema = self._create_enhanced_schema()
        
    def connect_to_database(self) -> bool:
        """Connect to Weaviate database"""
        try:
            self.client = weaviate.Client(
                url=self.config.weaviate_url,
                auth_client_secret=weaviate.AuthApiKey(api_key=self.config.weaviate_api_key)
            )
            
            # Test connection
            if self.client.is_ready():
                logger.info("✅ Connected to Weaviate database")
                return True
            else:
                logger.error("❌ Weaviate database not ready")
                return False
                
        except Exception as e:
            logger.error(f"❌ Failed to connect to database: {e}")
            return False
    
    def _create_enhanced_schema(self) -> Dict[str, Any]:
        """Create enhanced schema for graph data"""
        
        enhanced_schema = {
            "class": "EnhancedLegalDocument",
            "description": "Legal document with enhanced graph relations from MANUAL_ANALYSIS_GRAPH.md",
            "vectorizer": "text2vec-openai",
            "moduleConfig": {
                "text2vec-openai": {
                    "model": "ada-002",
                    "modelVersion": "002",
                    "type": "text"
                }
            },
            "properties": [
                # Existing properties
                {
                    "name": "text",
                    "dataType": ["text"],
                    "description": "The legal text content"
                },
                {
                    "name": "chunk_id", 
                    "dataType": ["string"],
                    "description": "Unique chunk identifier"
                },
                {
                    "name": "paragraph_id",
                    "dataType": ["string"], 
                    "description": "Paragraph identifier (§XX format)"
                },
                
                # Enhanced granularity properties
                {
                    "name": "granularity_level",
                    "dataType": ["string"],
                    "description": "Granularity type: paragraph, stykke, nummer, litra"
                },
                {
                    "name": "granularity_number",
                    "dataType": ["int"],
                    "description": "Granularity level number (1-4)"
                },
                {
                    "name": "parent_elements",
                    "dataType": ["string[]"],
                    "description": "Parent elements in hierarchy"
                },
                {
                    "name": "child_elements",
                    "dataType": ["string[]"],
                    "description": "Child elements in hierarchy"
                },
                {
                    "name": "underelementer_count",
                    "dataType": ["int"],
                    "description": "Number of sub-elements"
                },
                
                # Enhanced legal context
                {
                    "name": "legal_context",
                    "dataType": ["string"],
                    "description": "Legal context (law name)"
                },
                {
                    "name": "chapter_context", 
                    "dataType": ["string"],
                    "description": "Chapter context"
                },
                {
                    "name": "rule_complexity",
                    "dataType": ["string"],
                    "description": "Juridisk kompleksitet: simpel, medium, høj, højeste"
                },
                {
                    "name": "juridisk_centralitet",
                    "dataType": ["string"],
                    "description": "Juridisk centralitet: normal, høj"
                },
                
                # Enhanced relations
                {
                    "name": "outgoing_relations",
                    "dataType": ["text"],
                    "description": "JSON of outgoing relations with types and strength"
                },
                {
                    "name": "incoming_relations",
                    "dataType": ["text"],
                    "description": "JSON of incoming relations with types and strength"
                },
                {
                    "name": "relation_types",
                    "dataType": ["string[]"],
                    "description": "Types of relations: BEREGNING, BETINGELSE, etc."
                },
                {
                    "name": "relation_count",
                    "dataType": ["int"],
                    "description": "Total number of relations"
                },
                {
                    "name": "bidirectional_relations",
                    "dataType": ["text"],
                    "description": "JSON of bidirectional relations"
                },
                
                # Central node indicators
                {
                    "name": "is_central_node",
                    "dataType": ["boolean"],
                    "description": "Whether this is a central node in the graph"
                },
                {
                    "name": "centrality_score",
                    "dataType": ["number"],
                    "description": "Centrality score based on relation count"
                },
                
                # Multihop support
                {
                    "name": "multihop_paths",
                    "dataType": ["text"],
                    "description": "JSON of discovered multihop paths"
                },
                {
                    "name": "gateway_to",
                    "dataType": ["string[]"],
                    "description": "Entities this serves as gateway to"
                },
                
                # Performance metadata
                {
                    "name": "upload_version",
                    "dataType": ["string"],
                    "description": "Version of upload from MANUAL_ANALYSIS_GRAPH.md"
                },
                {
                    "name": "enhancement_level",
                    "dataType": ["string"],
                    "description": "Level of enhancement: basic, enhanced, full"
                }
            ]
        }
        
        return enhanced_schema
    
    def create_enhanced_schema(self) -> bool:
        """Create or update the enhanced schema in Weaviate"""
        try:
            # Check if class already exists
            existing_schema = self.client.schema.get()
            existing_classes = [cls['class'] for cls in existing_schema.get('classes', [])]
            
            if 'EnhancedLegalDocument' in existing_classes:
                logger.info("EnhancedLegalDocument class already exists, deleting...")
                self.client.schema.delete_class('EnhancedLegalDocument')
            
            # Create new enhanced schema
            self.client.schema.create_class(self.enhanced_schema)
            logger.info("✅ Created EnhancedLegalDocument schema")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to create schema: {e}")
            return False
    
    def upload_graph_data(self, graph_data: ParsedGraphData) -> UploadStats:
        """
        Upload complete graph data to Weaviate
        
        Args:
            graph_data: Parsed graph data from MANUAL_ANALYSIS_GRAPH.md
            
        Returns:
            UploadStats with upload results
        """
        logger.info("🚀 Starting graph data upload...")
        
        stats = UploadStats()
        
        # Convert to Weaviate format
        parser = ManualAnalysisParser()
        weaviate_objects = parser.export_to_weaviate_format(graph_data)
        
        # Enhance objects with additional metadata
        enhanced_objects = self._enhance_weaviate_objects(weaviate_objects, graph_data)
        
        # Upload in batches
        stats = self._batch_upload(enhanced_objects)
        
        logger.info(f"✅ Upload completed:")
        logger.info(f"   Entities uploaded: {stats.entities_uploaded}")
        logger.info(f"   Success rate: {stats.success_rate:.1%}")
        logger.info(f"   Total time: {stats.total_time:.2f}s")
        
        return stats
    
    def _enhance_weaviate_objects(self, weaviate_objects: List[Dict[str, Any]], 
                                 graph_data: ParsedGraphData) -> List[Dict[str, Any]]:
        """Enhance Weaviate objects with additional metadata"""
        
        # Get central nodes for centrality calculation
        central_nodes = {node[0]: node[1] for node in graph_data.central_nodes}
        
        enhanced_objects = []
        
        for obj in weaviate_objects:
            # Add centrality information
            chunk_id = obj['chunk_id']
            if chunk_id in central_nodes:
                obj['is_central_node'] = True
                obj['centrality_score'] = float(central_nodes[chunk_id])
            else:
                obj['is_central_node'] = False
                obj['centrality_score'] = float(obj.get('relation_count', 0))
            
            # Add granularity number
            granularity_map = {
                'paragraph': 1,
                'stykke': 2, 
                'nummer': 3,
                'litra': 4
            }
            obj['granularity_number'] = granularity_map.get(obj['granularity_level'], 1)
            
            # Add multihop support
            obj['multihop_paths'] = self._calculate_multihop_paths(chunk_id, graph_data)
            obj['gateway_to'] = self._calculate_gateway_entities(chunk_id, graph_data)
            
            # Add metadata
            obj['upload_version'] = "2.0_manual_analysis"
            obj['enhancement_level'] = "full"
            obj['chapter_context'] = self._determine_chapter(chunk_id)
            
            enhanced_objects.append(obj)
        
        logger.info(f"Enhanced {len(enhanced_objects)} objects with metadata")
        return enhanced_objects
    
    def _calculate_multihop_paths(self, chunk_id: str, graph_data: ParsedGraphData) -> str:
        """Calculate potential multihop paths for entity"""
        paths = []
        
        # Find relations for this entity
        entity_relations = [r for r in graph_data.relations 
                          if r.source == chunk_id or r.target == chunk_id]
        
        # Build simple 2-hop paths
        for rel in entity_relations[:5]:  # Limit to avoid huge data
            if rel.source == chunk_id:
                target = rel.target
                # Find relations from target
                second_hop = [r for r in graph_data.relations[:10] 
                            if r.source == target and r.target != chunk_id]
                for r2 in second_hop:
                    paths.append({
                        'path': f"{chunk_id} → {target} → {r2.target}",
                        'types': [rel.relation_type, r2.relation_type],
                        'strength': rel.strength * r2.strength
                    })
        
        return json.dumps(paths)
    
    def _calculate_gateway_entities(self, chunk_id: str, graph_data: ParsedGraphData) -> List[str]:
        """Calculate entities this serves as gateway to"""
        gateways = []
        
        # Find entities that this entity activates or coordinates
        gateway_types = ['BETINGELSE', 'KOORDINATION', 'UNDTAGELSE']
        
        for rel in graph_data.relations:
            if (rel.source == chunk_id and 
                rel.relation_type in gateway_types):
                gateways.append(rel.target)
        
        return gateways[:10]  # Limit to avoid huge lists
    
    def _determine_chapter(self, chunk_id: str) -> str:
        """Determine chapter context for entity"""
        if '§1' in chunk_id or '§2' in chunk_id:
            return "KAPITEL 1: GRUNDBESTEMMELSER"
        elif any(f'§{i}' in chunk_id for i in range(3, 9)):
            return "KAPITEL 2: INDKOMST & FRADRAG"
        elif '§9' in chunk_id:
            return "KAPITEL 3: LØNMODTAGERUDGIFTER"
        elif any(f'§{i}' in chunk_id for i in range(10, 16)):
            return "KAPITEL 4: SÆRLIGE INDKOMSTER"
        elif '§16' in chunk_id:
            return "KAPITEL 5: GODER & KAPITAL"
        else:
            return "UKENDT KAPITEL"
    
    def _batch_upload(self, objects: List[Dict[str, Any]], batch_size: int = 100) -> UploadStats:
        """Upload objects in batches for performance"""
        import time
        
        stats = UploadStats()
        start_time = time.time()
        
        try:
            with self.client.batch as batch:
                batch.batch_size = batch_size
                batch.dynamic = True
                
                for i, obj in enumerate(objects):
                    try:
                        # Add object to batch
                        batch.add_data_object(
                            data_object=obj,
                            class_name="EnhancedLegalDocument",
                            uuid=str(uuid.uuid5(uuid.NAMESPACE_DNS, obj['chunk_id']))
                        )
                        
                        stats.entities_uploaded += 1
                        
                        if (i + 1) % batch_size == 0:
                            logger.info(f"📦 Uploaded batch {(i + 1) // batch_size}, total: {i + 1}")
                    
                    except Exception as e:
                        logger.warning(f"⚠️ Error adding object {obj.get('chunk_id', 'unknown')}: {e}")
                        stats.batch_errors += 1
            
            stats.total_time = time.time() - start_time
            stats.success_rate = stats.entities_uploaded / len(objects) if objects else 0
            
        except Exception as e:
            logger.error(f"❌ Batch upload failed: {e}")
            stats.total_time = time.time() - start_time
        
        return stats
    
    def verify_upload(self, expected_count: int) -> bool:
        """Verify upload was successful"""
        try:
            result = self.client.query.aggregate("EnhancedLegalDocument").with_meta_count().do()
            
            actual_count = result['data']['Aggregate']['EnhancedLegalDocument'][0]['meta']['count']
            
            logger.info(f"📊 Upload verification:")
            logger.info(f"   Expected: {expected_count}")
            logger.info(f"   Actual: {actual_count}")
            
            success = actual_count >= expected_count * 0.95  # Allow 5% margin
            
            if success:
                logger.info("✅ Upload verification successful")
            else:
                logger.warning("⚠️ Upload verification failed - some objects missing")
            
            return success
            
        except Exception as e:
            logger.error(f"❌ Upload verification failed: {e}")
            return False

def upload_manual_analysis_to_database():
    """Main function to upload MANUAL_ANALYSIS_GRAPH.md to database"""
    print("🚀 JAILA RAG - Graph Database Upload")
    print("=" * 50)
    
    # Parse MANUAL_ANALYSIS_GRAPH.md
    parser = ManualAnalysisParser()
    file_path = "- gamle filer/graph_retriever/MANUAL_ANALYSIS_GRAPH.md"
    
    if not Path(file_path).exists():
        print(f"❌ File not found: {file_path}")
        return False
    
    print("📖 Parsing MANUAL_ANALYSIS_GRAPH.md...")
    graph_data = parser.parse_manual_analysis_file(file_path)
    
    print(f"✅ Parsed {len(graph_data.entities)} entities and {len(graph_data.relations)} relations")
    
    # Upload to database
    uploader = GraphDatabaseUploader()
    
    print("🔌 Connecting to database...")
    if not uploader.connect_to_database():
        print("❌ Failed to connect to database")
        return False
    
    print("🔧 Creating enhanced schema...")
    if not uploader.create_enhanced_schema():
        print("❌ Failed to create schema")
        return False
    
    print("📤 Uploading graph data...")
    stats = uploader.upload_graph_data(graph_data)
    
    print(f"✅ Upload completed with {stats.success_rate:.1%} success rate")
    
    # Verify upload
    print("🔍 Verifying upload...")
    success = uploader.verify_upload(len(graph_data.entities))
    
    if success:
        print("🎉 Graph database upload completed successfully!")
        print(f"   📊 {stats.entities_uploaded} enhanced legal entities uploaded")
        print(f"   🔗 {len(graph_data.relations)} bidirectional relations embedded")
        print(f"   ⏱️ Upload time: {stats.total_time:.2f}s")
        return True
    else:
        print("❌ Upload verification failed")
        return False

if __name__ == "__main__":
    upload_manual_analysis_to_database()