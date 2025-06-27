#!/usr/bin/env python3
"""
Embedding Manager - OpenAI embedding integration
Extracted from search_engine.py for modularity
"""

import os
from typing import List, Optional
from openai import OpenAI

# Import token tracking
try:
    from token_tracker import track_embedding_global
    TOKEN_TRACKING_AVAILABLE = True
except ImportError:
    TOKEN_TRACKING_AVAILABLE = False

# Note: load_dotenv() should be called by the main application, not by modules

class EmbeddingManager:
    """
    Manages OpenAI embeddings for semantic search
    Handles token tracking and dimension consistency
    """
    
    def __init__(self, verbose: bool = True):
        """
        Initialize embedding manager
        
        Args:
            verbose: Print debug information
        """
        self.verbose = verbose
        
        # Initialize OpenAI client
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable required for embedding manager")
        
        self.openai_client = OpenAI(api_key=api_key)
        
        if verbose:
            print("✅ Embedding Manager initialized with OpenAI client")
    
    def create_embedding(self, text: str, model: str = "text-embedding-3-large", dimensions: int = 1024) -> Optional[List[float]]:
        """
        Create embedding for text
        
        Args:
            text: Text to embed
            model: OpenAI embedding model to use
            dimensions: Embedding dimensions (1024 for compatibility)
            
        Returns:
            Embedding vector or None if failed
        """
        try:
            response = self.openai_client.embeddings.create(
                model=model,
                input=text,
                dimensions=dimensions
            )
            
            # Track token usage if available
            if TOKEN_TRACKING_AVAILABLE:
                track_embedding_global(
                    process_name="embedding_manager",
                    query=text,
                    response=response,
                    model=model,
                    metadata={
                        "dimensions": dimensions,
                        "text_length": len(text)
                    }
                )
            
            return response.data[0].embedding
            
        except Exception as e:
            if self.verbose:
                print(f"⚠️ Embedding creation failed: {e}")
            return None
    
    def create_query_embedding(self, query: str) -> Optional[List[float]]:
        """
        Create embedding specifically for search queries
        Uses standard settings optimized for search
        
        Args:
            query: Search query text
            
        Returns:
            Query embedding vector or None if failed
        """
        return self.create_embedding(
            text=query,
            model="text-embedding-3-large",
            dimensions=1024  # Force 1024 for compatibility with existing data
        ) 