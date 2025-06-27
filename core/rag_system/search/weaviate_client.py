#!/usr/bin/env python3
"""
Weaviate Client - Pure connection and configuration logic
Extracted from search_engine.py for modularity
"""

import weaviate
import os
from typing import Optional, Dict, Any

# Note: load_dotenv() should be called by the main application, not by modules

class WeaviateClient:
    """
    Pure Weaviate connection management
    Handles client initialization, headers, and basic connection testing
    """
    
    def __init__(self, weaviate_url: str = None, verbose: bool = True):
        """
        Initialize Weaviate client
        
        Args:
            weaviate_url: URL to Weaviate database (defaults to Hetzner production server)
            verbose: Print debug information
        """
        # Use Hetzner production server by default
        if weaviate_url is None:
            from ..config.database_config import DatabaseConfig
            db_config = DatabaseConfig.hetzner_production()
            weaviate_url = db_config.weaviate_url
            
        self.weaviate_url = weaviate_url
        self.verbose = verbose
        
        # Get OpenAI API key
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key and verbose:
            print("⚠️ ADVARSEL: OPENAI_API_KEY miljøvariabel mangler - semantic search vil ikke virke!")
        
        # Setup headers with OpenAI API key and dimension fix
        additional_headers = {}
        if openai_api_key:
            additional_headers["X-OpenAI-Api-Key"] = openai_api_key
            # Force 1024 dimensions for compatibility with existing data
            additional_headers["X-OpenAI-Dimensions"] = "1024"
        
        # Initialize Weaviate client
        self.client = weaviate.Client(
            url=weaviate_url,
            additional_headers=additional_headers
        )
        
        # Test connection
        if not self.test_connection():
            raise ConnectionError(f"Kan ikke forbinde til Weaviate på {weaviate_url}")
        
        if self.verbose:
            print(f"✅ Weaviate client forbundet ({weaviate_url})")
            if openai_api_key:
                print(f"✅ OpenAI API key konfigureret - semantic search aktiveret (1024 dims)")
    
    def test_connection(self) -> bool:
        """Test if Weaviate connection works"""
        try:
            self.client.schema.get()
            return True
        except Exception as e:
            if self.verbose:
                print(f"❌ Weaviate forbindelse fejlede: {e}")
            return False
    
    def get_database_stats(self) -> Dict:
        """Get database statistics"""
        try:
            # Get all objects count
            aggregate_result = (
                self.client.query
                .aggregate("LegalDocument")
                .with_meta_count()
                .do()
            )
            
            total_count = 0
            if aggregate_result and 'data' in aggregate_result:
                meta = aggregate_result['data']['Aggregate']['LegalDocument']
                if meta and len(meta) > 0:
                    total_count = meta[0].get('meta', {}).get('count', 0)
            
            # Get documents by type
            stats = {"total_documents": total_count}
            
            # Query different document types
            for doc_type in ['paragraf', 'note', 'heading']:
                try:
                    type_result = (
                        self.client.query
                        .aggregate("LegalDocument")
                        .with_where({
                            "path": ["type"],
                            "operator": "Equal", 
                            "valueText": doc_type
                        })
                        .with_meta_count()
                        .do()
                    )
                    
                    count = 0
                    if type_result and 'data' in type_result:
                        type_meta = type_result['data']['Aggregate']['LegalDocument']
                        if type_meta and len(type_meta) > 0:
                            count = type_meta[0].get('meta', {}).get('count', 0)
                    
                    stats[f"{doc_type}_count"] = count
                    
                except Exception:
                    stats[f"{doc_type}_count"] = 0
            
            return stats
            
        except Exception as e:
            if self.verbose:
                print(f"⚠️ Database stats fejl: {e}")
            return {"error": str(e)}
    
    def get_client(self) -> weaviate.Client:
        """Get the underlying Weaviate client"""
        return self.client 