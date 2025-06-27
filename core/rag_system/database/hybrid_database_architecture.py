#!/usr/bin/env python3
"""
JAILA RAG - Hybrid Multi-Version Database Architecture
Tre-tier system: Current, Complete, Graph
"""

import weaviate
import json
import logging
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, date
from pathlib import Path
import yaml
import time

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HybridDatabaseManager:
    """
    Manages hybrid three-tier database architecture:
    - Tier 1 (Current): Performance-optimized current versions
    - Tier 2 (Complete): All versions with temporal support
    - Tier 3 (Graph): Version-aware graph structures
    """
    
    def __init__(self, weaviate_url: str = None, openai_api_key: str = None):
        # Use Hetzner production server by default
        if weaviate_url is None:
            from ..config.database_config import DatabaseConfig
            db_config = DatabaseConfig.hetzner_production()
            weaviate_url = db_config.weaviate_url
            
        self.weaviate_url = weaviate_url
        self.openai_api_key = openai_api_key
        self.client = None
        
        # Tier configuration
        self.tiers = {
            "current": {
                "suffix": "Current",
                "description": "Performance-optimized current versions only",
                "retention_policy": "latest_only",
                "query_optimization": "speed_first"
            },
            "complete": {
                "suffix": "Document", 
                "description": "All versions with full temporal support",
                "retention_policy": "all_versions",
                "query_optimization": "temporal_first"
            },
            "graph": {
                "suffix": "Graph",
                "description": "Version-aware graph structures",
                "retention_policy": "version_synchronized",
                "query_optimization": "relationship_first"
            }
        }
        
        # Law domains configuration
        self.law_domains = {
            "ligningsloven": {
                "class_prefix": "Ligningsloven",
                "description": "Danish Tax Assessment Act",
                "current_class": "LigningslovenCurrent",
                "complete_class": "LigningslovenDocument", 
                "graph_class": "LigningslovenGraph"
            },
            "kildeskatteloven": {
                "class_prefix": "Kildeskatteloven", 
                "description": "Danish Tax Withholding Act",
                "current_class": "KildeskattelovenCurrent",
                "complete_class": "KildeskattelovenDocument",
                "graph_class": "KildeskattelovenGraph"
            },
            "statsskatteloven": {
                "class_prefix": "Statsskatteloven",
                "description": "Danish State Tax Act", 
                "current_class": "StatsskattelovenCurrent",
                "complete_class": "StatsskattelovenDocument",
                "graph_class": "StatsskattelovenGraph"
            },
            "aktieavancebeskatningsloven": {
                "class_prefix": "Aktieavancebeskatningsloven",
                "description": "Danish Capital Gains Tax Act",
                "current_class": "AktieavancebeskatningslovenCurrent", 
                "complete_class": "AktieavancebeskatningslovenDocument",
                "graph_class": "AktieavancebeskatningslovenGraph"
            },
            "skatteforvaltningsloven": {
                "class_prefix": "Skatteforvaltningsloven",
                "description": "Danish Tax Administration Act",
                "current_class": "SkatteforvaltningslovenCurrent",
                "complete_class": "SkatteforvaltningslovenDocument", 
                "graph_class": "SkatteforvaltningslovenGraph"
            },
            # NEW: Juridisk Vejledning (Den Juridiske Vejledning)
            "jurv": {
                "class_prefix": "JURV", 
                "description": "Danish Tax Legal Guidelines (Den Juridiske Vejledning)",
                "current_class": "JURVCurrent",
                "complete_class": "JURV2025Document",  # Year-specific for guidelines
                "graph_class": "JURVGraph",
                "document_type": "juridisk_vejledning",
                "temporal_strategy": "version_based",  # Version-based rather than law-based
                "version_pattern": "JURV_YYYY_V"  # JURV_2025_1, JURV_2025_2, etc.
            }
        }
        
    def connect_to_database(self) -> bool:
        """Connect to Weaviate database"""
        try:
            self.client = weaviate.Client(
                url=self.weaviate_url,
                additional_headers={
                    "X-OpenAI-Api-Key": self.openai_api_key
                } if self.openai_api_key else {}
            )
            
            # Test connection
            schema = self.client.schema.get()
            logger.info(f"✅ Connected to Weaviate. Found {len(schema.get('classes', []))} existing classes")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to connect to Weaviate: {e}")
            return False
    
    def create_tier_schemas(self) -> bool:
        """Create all tier schemas for all law domains"""
        try:
            for domain, config in self.law_domains.items():
                class_prefix = config["class_prefix"]
                
                # Create schemas for all three tiers
                for tier_name, tier_config in self.tiers.items():
                    class_name = f"{class_prefix}{tier_config['suffix']}"
                    
                    if tier_name == "graph":
                        schema = self._create_graph_schema(class_name, domain)
                    else:
                        schema = self._create_document_schema(class_name, domain, tier_name)
                    
                    # Check if class already exists
                    existing_classes = [cls["class"] for cls in self.client.schema.get().get("classes", [])]
                    
                    if class_name not in existing_classes:
                        self.client.schema.create_class(schema)
                        logger.info(f"✅ Created schema for {class_name}")
                    else:
                        logger.info(f"ℹ️  Schema for {class_name} already exists")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to create schemas: {e}")
            return False
    
    def _create_document_schema(self, class_name: str, domain: str, tier: str) -> Dict:
        """Create document schema for Current or Complete tiers"""
        
        # Base properties for all document tiers
        base_properties = [
            {"name": "chunk_id", "dataType": ["string"], "description": "Unique chunk identifier"},
            {"name": "text", "dataType": ["text"], "description": "Legal text content"},
            {"name": "title", "dataType": ["string"], "description": "Law title"},
            {"name": "paragraph", "dataType": ["string"], "description": "Paragraph reference"},
            {"name": "stk", "dataType": ["string"], "description": "Subsection reference"},
            {"name": "nr", "dataType": ["string"], "description": "Number reference"},
            {"name": "section", "dataType": ["string"], "description": "Section reference"},
            {"name": "status", "dataType": ["string"], "description": "Legal status"},
            {"name": "type", "dataType": ["string"], "description": "Chunk type"},
            {"name": "heading", "dataType": ["string"], "description": "Display heading"},
            {"name": "topic", "dataType": ["string"], "description": "Topic classification"},
            {"name": "rule_type", "dataType": ["string"], "description": "Rule classification"},
            {"name": "rule_type_confidence", "dataType": ["int"], "description": "Confidence score"},
            {"name": "rule_type_explanation", "dataType": ["string"], "description": "Legal reasoning"},
            {"name": "interpretation_flag", "dataType": ["boolean"], "description": "Requires interpretation"},
            {"name": "summary", "dataType": ["text"], "description": "LLM-generated summary"},
            {"name": "keywords", "dataType": ["string[]"], "description": "Extracted keywords"},
            {"name": "entities", "dataType": ["string[]"], "description": "Legal entities mentioned"},
            {"name": "dom_references", "dataType": ["string[]"], "description": "Court case references"},
            {"name": "jv_references", "dataType": ["string[]"], "description": "Juridisk Vejledning references"},
            {"name": "law_number", "dataType": ["string"], "description": "Law reference number"},
            {"name": "date", "dataType": ["string"], "description": "Publication date"},
            {"name": "llm_model_used", "dataType": ["string"], "description": "LLM model for enrichment"}
        ]
        
        # Temporal properties (enhanced for Complete tier)
        if tier == "complete":
            temporal_properties = [
                {"name": "law_version", "dataType": ["string"], "description": "Version identifier"},
                {"name": "effective_from", "dataType": ["string"], "description": "Effective from date"},
                {"name": "effective_to", "dataType": ["string"], "description": "Effective to date"},
                {"name": "version_supersedes", "dataType": ["string[]"], "description": "Superseded chunk IDs"},
                {"name": "version_priority", "dataType": ["int"], "description": "Version priority for sorting"},
                {"name": "version_group", "dataType": ["string"], "description": "Version group identifier"},
                {"name": "document_class", "dataType": ["string"], "description": "Document class name"},
                {"name": "temporal_metadata", "dataType": ["text"], "description": "JSON temporal metadata"}
            ]
        else:  # current tier - minimal temporal support
            temporal_properties = [
                {"name": "law_version", "dataType": ["string"], "description": "Current version identifier"},
                {"name": "effective_from", "dataType": ["string"], "description": "Current effective date"},
                {"name": "last_updated", "dataType": ["string"], "description": "Last update timestamp"}
            ]
        
        # Performance optimization properties
        performance_properties = [
            {"name": "tier_type", "dataType": ["string"], "description": f"Tier type: {tier}"},
            {"name": "domain", "dataType": ["string"], "description": f"Law domain: {domain}"},
            {"name": "upload_batch_id", "dataType": ["string"], "description": "Batch upload identifier"},
            {"name": "sync_timestamp", "dataType": ["string"], "description": "Sync timestamp"}
        ]
        
        # Combine all properties
        all_properties = base_properties + temporal_properties + performance_properties
        
        # Create schema
        schema = {
            "class": class_name,
            "description": f"{domain.title()} - {self.tiers[tier]['description']}",
            "vectorizer": "text2vec-openai",
            "moduleConfig": {
                "text2vec-openai": {
                    "model": "text-embedding-3-large",
                    "dimensions": 1024,
                    "type": "text"
                }
            },
            "properties": all_properties
        }
        
        return schema
    
    def _create_graph_schema(self, class_name: str, domain: str) -> Dict:
        """Create graph schema for Graph tier"""
        
        graph_properties = [
            {"name": "chunk_id", "dataType": ["string"], "description": "Unique node identifier"},
            {"name": "text", "dataType": ["text"], "description": "Legal text content"},
            {"name": "entity_type", "dataType": ["string"], "description": "Entity type"},
            {"name": "title", "dataType": ["string"], "description": "Entity title"},
            {"name": "summary", "dataType": ["text"], "description": "Entity summary"},
            {"name": "domain", "dataType": ["string"], "description": f"Law domain: {domain}"},
            {"name": "metadata", "dataType": ["text"], "description": "JSON metadata"},
            {"name": "relations", "dataType": ["text"], "description": "JSON relations"},
            {"name": "centrality_score", "dataType": ["number"], "description": "Centrality score"},
            {"name": "is_structural", "dataType": ["boolean"], "description": "Is structural node"},
            {"name": "law_version", "dataType": ["string"], "description": "Graph version"},
            {"name": "effective_from", "dataType": ["string"], "description": "Graph effective date"},
            {"name": "tier_type", "dataType": ["string"], "description": "Tier type: graph"},
            {"name": "sync_with_documents", "dataType": ["boolean"], "description": "Sync status with document tiers"}
        ]
        
        schema = {
            "class": class_name,
            "description": f"{domain.title()} - Graph Structure for Relational Queries",
            "vectorizer": "text2vec-openai", 
            "moduleConfig": {
                "text2vec-openai": {
                    "model": "text-embedding-3-large",
                    "dimensions": 1024,
                    "type": "text"
                }
            },
            "properties": graph_properties
        }
        
        return schema

class HybridVersionManager:
    """
    Manages version synchronization across the three tiers
    """
    
    def __init__(self, db_manager: HybridDatabaseManager):
        self.db_manager = db_manager
        self.client = db_manager.client
        
    def upload_new_version(self, jsonl_file_path: str, law_domain: str) -> Dict:
        """
        Upload new version following hybrid workflow:
        1. Upload to Complete tier (all versions)
        2. Replace Current tier (latest version only)
        3. Sync Graph tier
        4. Update metadata
        """
        
        logger.info(f"🚀 Starting hybrid upload for {law_domain}")
        upload_stats = {
            "complete_tier": {"uploaded": 0, "errors": 0},
            "current_tier": {"uploaded": 0, "errors": 0, "replaced": 0},
            "graph_tier": {"synced": 0, "errors": 0},
            "total_time": 0,
            "version_info": {}
        }
        
        start_time = time.time()
        
        try:
            # Step 1: Parse JSONL file
            chunks = self._parse_jsonl_file(jsonl_file_path)
            if not chunks:
                raise ValueError("No valid chunks found in JSONL file")
            
            # Extract version info from first chunk
            version_info = self._extract_version_info(chunks[0], law_domain)
            upload_stats["version_info"] = version_info
            
            # Step 2: Upload to Complete tier (all versions preserved)
            logger.info("📊 Step 2: Uploading to Complete tier...")
            complete_stats = self._upload_to_complete_tier(chunks, law_domain, version_info)
            upload_stats["complete_tier"] = complete_stats
            
            # Step 3: Replace Current tier (latest version only)
            logger.info("⚡ Step 3: Replacing Current tier...")
            current_stats = self._replace_current_tier(chunks, law_domain, version_info)
            upload_stats["current_tier"] = current_stats
            
            # Step 4: Sync Graph tier
            logger.info("🔗 Step 4: Syncing Graph tier...")
            graph_stats = self._sync_graph_tier(law_domain, version_info)
            upload_stats["graph_tier"] = graph_stats
            
            # Step 5: Update domain metadata
            self._update_domain_metadata(law_domain, version_info)
            
            upload_stats["total_time"] = time.time() - start_time
            logger.info(f"✅ Upload completed in {upload_stats['total_time']:.2f}s")
            
            return upload_stats
            
        except Exception as e:
            logger.error(f"❌ Upload failed: {e}")
            upload_stats["error"] = str(e)
            upload_stats["total_time"] = time.time() - start_time
            return upload_stats
    
    def _parse_jsonl_file(self, file_path: str) -> List[Dict]:
        """Parse JSONL file and validate structure"""
        chunks = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    if line.strip():
                        try:
                            chunk = json.loads(line)
                            
                            # Skip metadata chunks
                            if chunk.get("type") == "metadata":
                                continue
                            
                            # Validate required fields
                            required_fields = ["chunk_id", "text", "law_version"]
                            missing_fields = [field for field in required_fields if not chunk.get(field)]
                            
                            if missing_fields:
                                logger.warning(f"Line {line_num}: Missing fields {missing_fields}")
                                continue
                            
                            chunks.append(chunk)
                            
                        except json.JSONDecodeError as e:
                            logger.warning(f"Line {line_num}: JSON decode error: {e}")
                            continue
            
            logger.info(f"📄 Parsed {len(chunks)} valid chunks from {file_path}")
            return chunks
            
        except Exception as e:
            logger.error(f"❌ Failed to parse JSONL file: {e}")
            return []
    
    def _extract_version_info(self, sample_chunk: Dict, law_domain: str) -> Dict:
        """Extract version information from sample chunk"""
        
        version_info = {
            "law_version": sample_chunk.get("law_version", ""),
            "effective_from": sample_chunk.get("effective_from", ""),
            "effective_to": sample_chunk.get("effective_to"),
            "domain": law_domain,
            "document_class": sample_chunk.get("document_class", f"{law_domain.title()}Document"),
            "upload_timestamp": datetime.now().isoformat(),
            "is_current": True  # New uploads are always current
        }
        
        return version_info
    
    def _upload_to_complete_tier(self, chunks: List[Dict], law_domain: str, version_info: Dict) -> Dict:
        """Upload to Complete tier preserving all versions"""
        
        class_name = f"{self.db_manager.law_domains[law_domain]['class_prefix']}Document"
        stats = {"uploaded": 0, "errors": 0, "skipped": 0}
        
        # Get existing chunk IDs to avoid duplicates
        existing_ids = self._get_existing_chunk_ids(class_name)
        
        # Prepare chunks for upload
        upload_chunks = []
        for chunk in chunks:
            chunk_id = chunk["chunk_id"]
            
            if chunk_id in existing_ids:
                stats["skipped"] += 1
                continue
            
            # Add tier and sync metadata
            enhanced_chunk = chunk.copy()
            enhanced_chunk.update({
                "tier_type": "complete",
                "domain": law_domain,
                "upload_batch_id": f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                "sync_timestamp": datetime.now().isoformat(),
                "temporal_metadata": json.dumps(version_info)
            })
            
            upload_chunks.append({
                "class": class_name,
                "properties": enhanced_chunk
            })
        
        # Batch upload
        if upload_chunks:
            batch_stats = self._batch_upload(upload_chunks, class_name)
            stats.update(batch_stats)
        
        logger.info(f"📊 Complete tier: {stats['uploaded']} uploaded, {stats['skipped']} skipped")
        return stats
    
    def _replace_current_tier(self, chunks: List[Dict], law_domain: str, version_info: Dict) -> Dict:
        """Replace Current tier with latest version only"""
        
        class_name = f"{self.db_manager.law_domains[law_domain]['class_prefix']}Current"
        stats = {"uploaded": 0, "errors": 0, "replaced": 0}
        
        # Delete existing data in Current tier
        try:
            delete_result = self.client.batch.delete_objects(
                class_name=class_name,
                where={
                    "path": ["domain"],
                    "operator": "Equal",
                    "valueString": law_domain
                }
            )
            
            deleted_count = delete_result.get("results", {}).get("successful", 0)
            stats["replaced"] = deleted_count
            logger.info(f"🗑️  Replaced {deleted_count} objects in Current tier")
            
        except Exception as e:
            logger.warning(f"⚠️  Delete operation warning: {e}")
        
        # Upload new current version
        upload_chunks = []
        for chunk in chunks:
            # Simplified chunk for Current tier (performance optimized)
            current_chunk = {
                k: v for k, v in chunk.items() 
                if k not in ["version_supersedes", "temporal_metadata", "version_priority"]
            }
            
            # Add current tier metadata
            current_chunk.update({
                "tier_type": "current",
                "domain": law_domain,
                "last_updated": datetime.now().isoformat(),
                "sync_timestamp": datetime.now().isoformat()
            })
            
            upload_chunks.append({
                "class": class_name,
                "properties": current_chunk
            })
        
        # Batch upload
        if upload_chunks:
            batch_stats = self._batch_upload(upload_chunks, class_name)
            stats.update(batch_stats)
        
        logger.info(f"⚡ Current tier: {stats['uploaded']} uploaded, {stats['replaced']} replaced")
        return stats
    
    def _sync_graph_tier(self, law_domain: str, version_info: Dict) -> Dict:
        """Sync Graph tier with document changes"""
        
        class_name = f"{self.db_manager.law_domains[law_domain]['class_prefix']}Graph"
        stats = {"synced": 0, "errors": 0}
        
        # Check if graph class exists
        existing_classes = [cls["class"] for cls in self.client.schema.get().get("classes", [])]
        
        if class_name not in existing_classes:
            logger.info(f"ℹ️  Graph class {class_name} not found, skipping sync")
            return stats
        
        # Update graph metadata to reflect new document version
        try:
            # Mark all graph entities as needing sync
            where_filter = {
                "path": ["domain"],
                "operator": "Equal", 
                "valueString": law_domain
            }
            
            # Get all graph entities
            result = self.client.query.get(class_name, ["chunk_id"]) \
                .with_where(where_filter) \
                .with_limit(1000) \
                .do()
            
            entities = result.get("data", {}).get("Get", {}).get(class_name, [])
            
            # Update sync status
            for entity in entities:
                chunk_id = entity["chunk_id"]
                
                # Update entity with new sync metadata
                self.client.data_object.update(
                    uuid=self._get_object_uuid(class_name, chunk_id),
                    class_name=class_name,
                    properties={
                        "sync_with_documents": True,
                        "law_version": version_info["law_version"],
                        "effective_from": version_info["effective_from"]
                    }
                )
                
                stats["synced"] += 1
            
            logger.info(f"🔗 Graph tier: {stats['synced']} entities synced")
            
        except Exception as e:
            logger.error(f"❌ Graph sync error: {e}")
            stats["errors"] += 1
        
        return stats
    
    def _update_domain_metadata(self, law_domain: str, version_info: Dict):
        """Update domain metadata with new version info"""
        
        self.db_manager.law_domains[law_domain]["current_version"] = version_info["law_version"]
        self.db_manager.law_domains[law_domain]["versions"][version_info["law_version"]] = {
            "effective_from": version_info["effective_from"],
            "effective_to": version_info["effective_to"],
            "upload_timestamp": version_info["upload_timestamp"],
            "is_current": version_info["is_current"]
        }
        
        # Save to metadata file
        metadata_file = Path("config/domain_metadata.yaml")
        metadata_file.parent.mkdir(exist_ok=True)
        
        with open(metadata_file, 'w', encoding='utf-8') as f:
            yaml.dump(self.db_manager.law_domains, f, default_flow_style=False, allow_unicode=True)
    
    def _get_existing_chunk_ids(self, class_name: str) -> set:
        """Get existing chunk IDs from a class"""
        
        try:
            result = self.client.query.get(class_name, ["chunk_id"]) \
                .with_limit(10000) \
                .do()
            
            chunks = result.get("data", {}).get("Get", {}).get(class_name, [])
            return {chunk["chunk_id"] for chunk in chunks if chunk.get("chunk_id")}
            
        except Exception as e:
            logger.warning(f"⚠️  Could not get existing IDs: {e}")
            return set()
    
    def _batch_upload(self, objects: List[Dict], class_name: str, batch_size: int = 50) -> Dict:
        """Batch upload objects to Weaviate"""
        
        stats = {"uploaded": 0, "errors": 0}
        
        try:
            with self.client.batch as batch:
                batch.batch_size = batch_size
                
                for obj in objects:
                    batch.add_data_object(
                        data_object=obj["properties"],
                        class_name=obj["class"]
                    )
                    
                    stats["uploaded"] += 1
                    
                    # Rate limiting
                    if stats["uploaded"] % batch_size == 0:
                        time.sleep(0.1)
            
        except Exception as e:
            logger.error(f"❌ Batch upload error: {e}")
            stats["errors"] += 1
        
        return stats
    
    def _get_object_uuid(self, class_name: str, chunk_id: str) -> str:
        """Get UUID for object by chunk_id"""
        
        try:
            result = self.client.query.get(class_name, ["chunk_id"]) \
                .with_where({
                    "path": ["chunk_id"],
                    "operator": "Equal",
                    "valueString": chunk_id
                }) \
                .with_additional(["id"]) \
                .with_limit(1) \
                .do()
            
            objects = result.get("data", {}).get("Get", {}).get(class_name, [])
            if objects:
                return objects[0]["_additional"]["id"]
            
        except Exception as e:
            logger.warning(f"⚠️  Could not get UUID for {chunk_id}: {e}")
        
        return None

if __name__ == "__main__":
    # Example usage
    db_manager = HybridDatabaseManager()
    
    if db_manager.connect_to_database():
        print("✅ Connected to database")
        
        # Create all tier schemas
        if db_manager.create_tier_schemas():
            print("✅ All schemas created successfully")
        
        # Initialize version manager
        version_manager = HybridVersionManager(db_manager)
        print("✅ Hybrid database architecture ready")
        
    else:
        print("❌ Failed to initialize database") 