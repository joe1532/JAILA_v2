#!/usr/bin/env python3
"""
Database Configuration for JAILA RAG System
==========================================

Provides configuration for Weaviate database connection and other data sources.
"""

import os
from dataclasses import dataclass
from typing import Optional

@dataclass
class DatabaseConfig:
    """Configuration for database connections"""
    
    # Weaviate settings
    weaviate_url: str = "http://localhost:8080"
    weaviate_api_key: Optional[str] = None
    weaviate_timeout: int = 30
    
    # Collection/Class names
    legal_document_class: str = "LegalDocument"
    enhanced_legal_document_class: str = "EnhancedLegalDocument"
    
    # Connection settings
    connection_retries: int = 3
    connection_timeout: int = 10
    
    # Performance settings
    batch_size: int = 100
    cache_enabled: bool = True
    cache_ttl: int = 3600  # 1 hour
    
    def __post_init__(self):
        """Initialize configuration from environment variables if available"""
        
        # Override with environment variables if present
        self.weaviate_url = os.getenv("WEAVIATE_URL", self.weaviate_url)
        self.weaviate_api_key = os.getenv("WEAVIATE_API_KEY", self.weaviate_api_key)
        
        # Parse timeout from env
        try:
            self.weaviate_timeout = int(os.getenv("WEAVIATE_TIMEOUT", str(self.weaviate_timeout)))
        except ValueError:
            pass
        
        # Parse batch size from env
        try:
            self.batch_size = int(os.getenv("WEAVIATE_BATCH_SIZE", str(self.batch_size)))
        except ValueError:
            pass
    
    @classmethod
    def from_env(cls) -> 'DatabaseConfig':
        """Create configuration from environment variables"""
        return cls()
    
    @classmethod
    def local_development(cls) -> 'DatabaseConfig':
        """Create configuration for local development"""
        return cls(
            weaviate_url="http://localhost:8080",
            weaviate_api_key=None,
            connection_retries=3,
            cache_enabled=True
        )
    
    @classmethod
    def production(cls, api_key: str, url: str = "https://your-cluster.weaviate.network") -> 'DatabaseConfig':
        """Create configuration for production"""
        return cls(
            weaviate_url=url,
            weaviate_api_key=api_key,
            connection_retries=5,
            connection_timeout=30,
            cache_enabled=True,
            cache_ttl=7200  # 2 hours
        )
    
    @classmethod
    def hetzner_production(cls) -> 'DatabaseConfig':
        """Create configuration for Hetzner server production"""
        return cls(
            weaviate_url="http://37.27.205.43:8080",
            weaviate_api_key=None,  # No API key needed for HTTP
            connection_retries=3,
            connection_timeout=15,  # Slightly longer for network latency
            cache_enabled=True,
            cache_ttl=3600  # 1 hour
        )
    
    def validate(self) -> bool:
        """Validate configuration"""
        if not self.weaviate_url:
            raise ValueError("Weaviate URL cannot be empty")
        
        if not self.weaviate_url.startswith(('http://', 'https://')):
            raise ValueError("Weaviate URL must start with http:// or https://")
        
        if self.connection_retries < 1:
            raise ValueError("Connection retries must be at least 1")
        
        if self.connection_timeout < 1:
            raise ValueError("Connection timeout must be at least 1 second")
        
        return True
    
    def __str__(self) -> str:
        """String representation (safe - no API keys)"""
        return f"DatabaseConfig(url={self.weaviate_url}, timeout={self.weaviate_timeout}s, retries={self.connection_retries})" 