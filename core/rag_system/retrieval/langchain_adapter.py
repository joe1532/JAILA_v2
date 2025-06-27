#!/usr/bin/env python3
"""
LangChain Document Adapter - Convert SearchEngine results to LangChain Documents
Extracted from WeaviateRetriever in juridisk_rag_langchain.py
"""

from typing import List, Dict, Optional
from dataclasses import dataclass

try:
    from langchain.schema import Document
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    # Create mock Document class for type hints
    class Document:
        def __init__(self, page_content: str, metadata: Dict):
            self.page_content = page_content
            self.metadata = metadata

from ..search import SearchEngine

@dataclass
class RetrievalConfig:
    """Configuration for document retrieval"""
    max_documents_per_search: int = 5
    search_strategy: str = "auto"
    include_metadata: bool = True
    include_reference_in_content: bool = True
    max_content_length: int = 5000

class LangChainDocumentAdapter:
    """
    LangChain-compatible adapter that converts SearchEngine results to LangChain Documents
    Extracted from WeaviateRetriever class
    """
    
    def __init__(self, search_engine: SearchEngine, config: RetrievalConfig = None, verbose: bool = False):
        """
        Initialize LangChain document adapter
        
        Args:
            search_engine: Modular SearchEngine instance
            config: Retrieval configuration
            verbose: Print debug information
        """
        self.search_engine = search_engine
        self.config = config or RetrievalConfig()
        self.verbose = verbose
        
        if not LANGCHAIN_AVAILABLE and verbose:
            print("⚠️ LangChain not available - using mock Document class")
        
        if verbose:
            print("✅ LangChain Document Adapter initialized")
    
    def get_relevant_documents(self, query: str, limit: Optional[int] = None) -> List[Document]:
        """
        Get relevant documents and convert to LangChain Documents
        
        Args:
            query: Search query
            limit: Maximum number of documents (overrides config)
            
        Returns:
            List of LangChain Document objects
        """
        # Use provided limit or config default
        max_docs = limit or self.config.max_documents_per_search
        
        # Use SearchEngine to find documents
        search_results = self.search_engine.search(
            query=query,
            limit=max_docs,
            search_type=self.config.search_strategy
        )
        
        if self.verbose:
            print(f"🔍 Retrieved {len(search_results)} documents for query: '{query[:50]}...'")
        
        # Convert to LangChain Document format
        documents = []
        for result in search_results:
            doc = self._convert_to_langchain_document(result)
            documents.append(doc)
        
        return documents
    
    def _convert_to_langchain_document(self, result: Dict) -> Document:
        """
        Convert SearchEngine result to LangChain Document
        
        Args:
            result: SearchEngine result dictionary
            
        Returns:
            LangChain Document object
        """
        # Build metadata
        metadata = {}
        
        if self.config.include_metadata:
            metadata = {
                "chunk_id": result.get('chunk_id', ''),
                "title": result.get('title', ''),
                "paragraph": result.get('paragraph', ''),
                "stk": result.get('stk', ''),
                "nr": result.get('nr', ''),
                "type": result.get('type', ''),
                "law_number": result.get('law_number', ''),
                "document_name": result.get('document_name', ''),
                "reference": self._build_reference_string(result),
                "score": result.get('score', 0.0),
                "search_method": result.get('search_method', 'unknown')
            }
        
        # Build page content
        page_content = result.get('text', '')
        
        # Truncate if too long
        if len(page_content) > self.config.max_content_length:
            page_content = page_content[:self.config.max_content_length] + "..."
            if self.verbose:
                print(f"⚠️ Content truncated to {self.config.max_content_length} characters")
        
        # Add reference to content if enabled
        if self.config.include_reference_in_content and result.get('paragraph'):
            reference = self._build_reference_string(result)
            page_content = f"[{reference}]\n\n{page_content}"
        
        return Document(
            page_content=page_content,
            metadata=metadata
        )
    
    def _build_reference_string(self, result: Dict) -> str:
        """
        Build reference string from search result
        Extracted from original WeaviateRetriever._build_reference_string
        
        Args:
            result: SearchEngine result dictionary
            
        Returns:
            Formatted reference string
        """
        parts = []
        
        # Add law/document name
        if result.get('document_name'):
            parts.append(result['document_name'])
        elif result.get('law_number'):
            parts.append(f"Lov {result['law_number']}")
        
        # Add paragraph
        if result.get('paragraph'):
            parts.append(f"§ {result['paragraph']}")
        
        # Add stykke
        if result.get('stk'):
            parts.append(f"stk. {result['stk']}")
        
        # Add nummer
        if result.get('nr'):
            parts.append(f"nr. {result['nr']}")
        
        return ", ".join(parts) if parts else "Ukendt reference"
    
    def search_with_strategy(self, query: str, strategy: str, limit: Optional[int] = None) -> List[Document]:
        """
        Search with specific strategy
        
        Args:
            query: Search query
            strategy: Search strategy (semantic, paragraph, keyword, etc.)
            limit: Maximum number of documents
            
        Returns:
            List of LangChain Document objects
        """
        max_docs = limit or self.config.max_documents_per_search
        
        # Use specific search method based on strategy
        if strategy == "semantic":
            search_results = self.search_engine.semantic_search(query, max_docs)
        elif strategy == "paragraph":
            search_results = self.search_engine.paragraph_search(query, max_docs)
        elif strategy == "keyword":
            search_results = self.search_engine.keyword_search(query, max_docs)
        else:
            # Default to auto strategy
            search_results = self.search_engine.search(query, max_docs, strategy)
        
        if self.verbose:
            print(f"🎯 {strategy.upper()} search: {len(search_results)} documents")
        
        # Convert to LangChain Documents
        documents = []
        for result in search_results:
            doc = self._convert_to_langchain_document(result)
            documents.append(doc)
        
        return documents
    
    def get_document_by_id(self, chunk_id: str) -> Optional[Document]:
        """
        Get specific document by chunk ID
        
        Args:
            chunk_id: Chunk identifier
            
        Returns:
            LangChain Document or None if not found
        """
        result = self.search_engine.get_chunk_by_id(chunk_id)
        
        if result:
            return self._convert_to_langchain_document(result)
        
        return None
    
    def test_retrieval(self, test_query: str = "§ 2") -> bool:
        """
        Test retrieval functionality
        
        Args:
            test_query: Query to test with
            
        Returns:
            True if retrieval works
        """
        try:
            documents = self.get_relevant_documents(test_query, limit=1)
            
            if documents and len(documents) > 0:
                if self.verbose:
                    print(f"✅ Retrieval test successful: {len(documents)} documents")
                return True
            else:
                if self.verbose:
                    print("⚠️ Retrieval test: No documents returned")
                return False
                
        except Exception as e:
            if self.verbose:
                print(f"❌ Retrieval test failed: {e}")
            return False 