#!/usr/bin/env python3
"""
Search Orchestrator - Main SearchEngine implementation
Coordinates all search components for backwards compatibility
"""

import time
import re
from typing import List, Dict, Optional
from .weaviate_client import WeaviateClient
from .embedding_manager import EmbeddingManager
from .search_strategies import SearchStrategies
from ..config.database_config import DatabaseConfig

class SearchEngine:
    """
    Main SearchEngine orchestrator - maintains backwards compatibility
    Now uses modular components internally
    """
    
    def __init__(self, weaviate_url: str = None, verbose: bool = True, enable_graph_retrieval: bool = False):
        """
        Initialize search engine with modular components
        
        Args:
            weaviate_url: URL to Weaviate database (defaults to Hetzner production server)
            verbose: Print debug information
            enable_graph_retrieval: Enable graph-enhanced retrieval (future)
        """
        self.verbose = verbose
        self.enable_graph_retrieval = enable_graph_retrieval
        
        # Use Hetzner production server by default
        if weaviate_url is None:
            db_config = DatabaseConfig.hetzner_production()
            weaviate_url = db_config.weaviate_url
        
        # Initialize modular components
        try:
            # Core Weaviate connection
            self.weaviate_client = WeaviateClient(weaviate_url, verbose)
            
            # Embedding management
            self.embedding_manager = EmbeddingManager(verbose)
            
            # Search strategies
            self.search_strategies = SearchStrategies(
                self.weaviate_client, 
                self.embedding_manager, 
                verbose
            )
            
            if verbose:
                print(f"✅ Modular Search Engine initialized successfully (URL: {weaviate_url})")
                
        except Exception as e:
            if verbose:
                print(f"❌ Search Engine initialization failed: {e}")
            raise
        
        # Graph retrieval initialization (future feature)
        if enable_graph_retrieval:
            if verbose:
                print("⚠️ Graph retrieval will be implemented in Phase 4")
    
    def search(self, query: str, limit: int = 5, search_type: str = "auto") -> List[Dict]:
        """
        Main search method that determines the best search strategy based on query content
        """
        try:
            # Use SearchStrategies to determine and execute search
            return self.search_strategies.execute_search(query, limit, search_type)
        except Exception as e:
            if self.verbose:
                print(f"❌ Search error: {e}")
            return []

    def semantic_search(self, query: str, limit: int = 5) -> List[Dict]:
        """Public semantic search method - for compatibility"""
        return self.search_strategies.search_semantic(query, limit)

    def paragraph_search(self, query: str, limit: int = 5) -> List[Dict]:
        """Public paragraph search method - for compatibility"""  
        return self.search_strategies.search_precise_paragraph(query, limit)

    def keyword_search(self, query: str, limit: int = 5) -> List[Dict]:
        """Public keyword search method - for compatibility"""
        return self.search_strategies.search_keyword(query, limit)

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict]:
        """Get specific chunk by ID"""
        try:
            results = (
                self.weaviate_client.client.query
                .get("LegalDocument", [
                    "text", "title", "topic", "heading", "nr", "type",
                    "chunk_id", "law_number", "document_name"
                ])
                .with_where({
                    "path": ["chunk_id"],
                    "operator": "Equal",
                    "valueText": chunk_id
                })
                .with_limit(1)
                .do()
            )
            
            chunks = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
            if chunks:
                return self.search_strategies._format_search_results(chunks, "direct_id")[0]
            
        except Exception as e:
            if self.verbose:
                print(f"❌ Error retrieving chunk {chunk_id}: {e}")
        
        return None

    def get_database_stats(self) -> Dict:
        """Get database statistics"""
        return self.weaviate_client.get_database_stats()

    def test_connection(self) -> bool:
        """Test if connection to Weaviate is working"""
        return self.weaviate_client.test_connection()

    # === DETECTION METHODS ===

    def detect_paragraph_references(self, query: str) -> List[str]:
        """Detect paragraph references in query"""
        return self.search_strategies.detect_paragraph_references(query)

    def detect_law_filter(self, query: str) -> Optional[str]:
        """Detect which law is referenced in the query"""
        return self.search_strategies.detect_law_filter(query)

    def detect_stykke_references(self, query: str) -> List[str]:
        """Detect stykke (subsection) references in query"""
        import re
        patterns = [
            r'stk\.?\s*(\d+)',     # stk. 7, stk 7
            r'stykke\s*(\d+)',     # stykke 7
        ]
        
        stykke_refs = []
        for pattern in patterns:
            matches = re.findall(pattern, query.lower())
            stykke_refs.extend(matches)
        
        return list(set(stykke_refs))

    def detect_nummer_references(self, query: str) -> List[str]:
        """Detect nummer (number) references in query"""
        import re
        patterns = [
            r'nr\.?\s*(\d+)',      # nr. 5, nr 5
            r'nummer\s*(\d+)',     # nummer 5
        ]
        
        nummer_refs = []
        for pattern in patterns:
            matches = re.findall(pattern, query.lower())
            nummer_refs.extend(matches)
        
        return list(set(nummer_refs))

 