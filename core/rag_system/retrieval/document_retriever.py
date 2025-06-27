#!/usr/bin/env python3
"""
Document Retriever - Main coordinator for document retrieval operations
Native implementation without LangChain dependencies
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import time

from ..search import SearchEngine

# Native Document class (NO LangChain dependency)
class Document:
    """Native document class to replace LangChain Document"""
    def __init__(self, page_content: str, metadata: Dict = None):
        self.page_content = page_content
        self.metadata = metadata or {}
    
    def __repr__(self):
        return f"Document(page_content='{self.page_content[:100]}...', metadata={list(self.metadata.keys())})"

@dataclass
class RetrievalConfig:
    """Configuration for document retrieval"""
    max_documents_per_search: int = 5
    search_strategy: str = "auto"
    enable_query_enhancement: bool = True
    enable_result_filtering: bool = True

@dataclass
class RetrievalResult:
    """Result from document retrieval operation"""
    documents: List[Document]
    search_method: str
    query_time: float
    total_documents: int
    metadata: Dict

class DocumentRetriever:
    """
    Main document retriever that coordinates all retrieval operations
    Provides both raw SearchEngine results and LangChain-compatible documents
    """
    
    def __init__(self, search_engine: SearchEngine, config: RetrievalConfig = None, verbose: bool = False):
        """
        Initialize document retriever
        
        Args:
            search_engine: Modular SearchEngine instance
            config: Retrieval configuration
            verbose: Print debug information
        """
        self.search_engine = search_engine
        self.config = config or RetrievalConfig()
        self.verbose = verbose
        
        # Statistics tracking
        self.retrieval_stats = {
            "total_queries": 0,
            "total_documents_retrieved": 0,
            "average_query_time": 0.0,
            "strategy_usage": {}
        }
        
        if verbose:
            print("✅ Document Retriever initialized")
            print(f"   Max documents per search: {self.config.max_documents_per_search}")
            print(f"   Default strategy: {self.config.search_strategy}")
    
    def retrieve(self, query: str, strategy: Optional[str] = None, 
                limit: Optional[int] = None) -> RetrievalResult:
        """
        Retrieve documents for query using native implementation
        
        Args:
            query: Search query
            strategy: Search strategy (overrides config)
            limit: Maximum documents (overrides config)
            
        Returns:
            RetrievalResult with documents and metadata
        """
        start_time = time.time()
        
        # Use provided parameters or config defaults
        search_strategy = strategy or self.config.search_strategy
        max_docs = limit or self.config.max_documents_per_search
        
        if self.verbose:
            print(f"🔍 Retrieving documents for: '{query[:50]}...'")
            print(f"   Strategy: {search_strategy}, Limit: {max_docs}")
        
        try:
            # Get raw search results
            raw_results = self.retrieve_raw(query, search_strategy, max_docs)
            
            # Convert to native Document objects
            documents = self._convert_to_documents(raw_results)
            
            query_time = time.time() - start_time
            
            # Update statistics
            self._update_stats(search_strategy, len(documents), query_time)
            
            result = RetrievalResult(
                documents=documents,
                search_method=search_strategy,
                query_time=query_time,
                total_documents=len(documents),
                metadata={
                    "query": query,
                    "timestamp": time.time(),
                    "config": {
                        "strategy": search_strategy,
                        "limit": max_docs
                    }
                }
            )
            
            if self.verbose:
                print(f"✅ Retrieved {len(documents)} documents in {query_time:.3f}s")
            
            return result
            
        except Exception as e:
            if self.verbose:
                print(f"❌ Retrieval failed: {e}")
            raise
    
    def retrieve_raw(self, query: str, strategy: Optional[str] = None, 
                    limit: Optional[int] = None) -> List[Dict]:
        """
        Retrieve raw SearchEngine results (not LangChain Documents)
        
        Args:
            query: Search query
            strategy: Search strategy
            limit: Maximum documents
            
        Returns:
            List of raw search result dictionaries
        """
        search_strategy = strategy or self.config.search_strategy
        max_docs = limit or self.config.max_documents_per_search
        
        if strategy == "semantic":
            return self.search_engine.semantic_search(query, max_docs)
        elif strategy == "paragraph":
            return self.search_engine.paragraph_search(query, max_docs)
        elif strategy == "keyword":
            return self.search_engine.keyword_search(query, max_docs)
        else:
            return self.search_engine.search(query, max_docs, search_strategy)
    
    def multihop_retrieve(self, queries: List[str], strategy: Optional[str] = None) -> Dict[str, RetrievalResult]:
        """
        Retrieve documents for multiple queries (multihop)
        
        Args:
            queries: List of search queries
            strategy: Search strategy for all queries
            
        Returns:
            Dictionary mapping queries to RetrievalResults
        """
        results = {}
        
        if self.verbose:
            print(f"🔗 Multihop retrieval for {len(queries)} queries")
        
        for i, query in enumerate(queries):
            if self.verbose:
                print(f"   Hop {i+1}: '{query[:50]}...'")
            
            result = self.retrieve(query, strategy)
            results[query] = result
        
        return results
    
    def _convert_to_documents(self, raw_results: List[Dict]) -> List[Document]:
        """Convert raw search results to native Document objects"""
        documents = []
        for result in raw_results:
            doc = self._convert_single_to_document(result)
            if doc:
                documents.append(doc)
        return documents
    
    def _convert_single_to_document(self, raw_result: Dict) -> Optional[Document]:
        """Convert single raw result to native Document"""
        try:
            # Extract text content
            page_content = raw_result.get('text', '') or raw_result.get('content', '')
            if not page_content:
                return None
            
            # Build metadata
            metadata = {
                'chunk_id': raw_result.get('chunk_id'),
                'title': raw_result.get('title'),
                'source': raw_result.get('source'),
                'paragraph': raw_result.get('paragraph'),
                'stk': raw_result.get('stk'),
                'nr': raw_result.get('nr'),
                'type': raw_result.get('type'),
                'law_number': raw_result.get('law_number'),
                'search_method': raw_result.get('search_method'),
                'certainty': raw_result.get('certainty'),
            }
            
            # Remove None values
            metadata = {k: v for k, v in metadata.items() if v is not None}
            
            return Document(page_content=page_content, metadata=metadata)
            
        except Exception as e:
            if self.verbose:
                print(f"❌ Failed to convert document: {e}")
            return None
    
    def get_by_id(self, chunk_id: str) -> Optional[Document]:
        """
        Get specific document by chunk ID
        
        Args:
            chunk_id: Chunk identifier
            
        Returns:
            Native Document or None
        """
        # Use search engine to get document by ID
        try:
            # This would need to be implemented in SearchEngine
            raw_doc = self.search_engine.get_document_by_id(chunk_id)
            if raw_doc:
                return self._convert_single_to_document(raw_doc)
            return None
        except Exception as e:
            if self.verbose:
                print(f"❌ Failed to get document {chunk_id}: {e}")
            return None
    
    def analyze_query_for_retrieval(self, query: str) -> Dict:
        """
        Analyze query to determine optimal retrieval strategy
        
        Args:
            query: Query to analyze
            
        Returns:
            Analysis with recommended strategy
        """
        # Use SearchEngine's detection methods
        paragraph_refs = self.search_engine.detect_paragraph_references(query)
        stykke_refs = self.search_engine.detect_stykke_references(query)
        nummer_refs = self.search_engine.detect_nummer_references(query)
        law_filter = self.search_engine.detect_law_filter(query)
        
        # Determine complexity and strategy
        has_specific_refs = bool(paragraph_refs or stykke_refs or nummer_refs)
        has_law_context = bool(law_filter)
        
        if has_specific_refs:
            recommended_strategy = "paragraph"
            complexity = "simple" if len(paragraph_refs) == 1 else "medium"
        elif has_law_context:
            recommended_strategy = "semantic"
            complexity = "medium"
        else:
            recommended_strategy = "auto"
            complexity = "complex"
        
        return {
            "query": query,
            "paragraph_references": paragraph_refs,
            "stykke_references": stykke_refs,
            "nummer_references": nummer_refs,
            "law_filter": law_filter,
            "has_specific_references": has_specific_refs,
            "has_law_context": has_law_context,
            "recommended_strategy": recommended_strategy,
            "complexity": complexity,
            "confidence": 0.8 if has_specific_refs else 0.6
        }
    
    def _update_stats(self, strategy: str, doc_count: int, query_time: float):
        """Update retrieval statistics"""
        self.retrieval_stats["total_queries"] += 1
        self.retrieval_stats["total_documents_retrieved"] += doc_count
        
        # Update average query time
        total_time = (self.retrieval_stats["average_query_time"] * 
                     (self.retrieval_stats["total_queries"] - 1) + query_time)
        self.retrieval_stats["average_query_time"] = total_time / self.retrieval_stats["total_queries"]
        
        # Update strategy usage
        if strategy not in self.retrieval_stats["strategy_usage"]:
            self.retrieval_stats["strategy_usage"][strategy] = 0
        self.retrieval_stats["strategy_usage"][strategy] += 1
    
    def get_retrieval_stats(self) -> Dict:
        """Get retrieval statistics"""
        return self.retrieval_stats.copy()
    
    def reset_stats(self):
        """Reset retrieval statistics"""
        self.retrieval_stats = {
            "total_queries": 0,
            "total_documents_retrieved": 0,
            "average_query_time": 0.0,
            "strategy_usage": {}
        }
        
        if self.verbose:
            print("🔄 Retrieval statistics reset")
    
    def test_retrieval_system(self) -> Dict[str, bool]:
        """
        Test all retrieval components
        
        Returns:
            Dictionary with test results
        """
        results = {}
        
        # Test SearchEngine connection
        results["search_engine_connection"] = self.search_engine.test_connection()
        
        # Test LangChain adapter
        results["langchain_adapter"] = self.langchain_adapter.test_retrieval()
        
        # Test different strategies
        test_query = "§ 2"
        
        for strategy in ["auto", "semantic", "paragraph", "keyword"]:
            try:
                docs = self.retrieve(test_query, strategy, limit=1)
                results[f"strategy_{strategy}"] = len(docs.documents) > 0
            except Exception as e:
                results[f"strategy_{strategy}"] = False
                if self.verbose:
                    print(f"❌ Strategy {strategy} test failed: {e}")
        
        # Overall system health
        results["overall_system"] = all([
            results["search_engine_connection"],
            results["langchain_adapter"],
            any([results[f"strategy_{s}"] for s in ["auto", "semantic", "paragraph"]])
        ])
        
        if self.verbose:
            passed = sum(1 for v in results.values() if v)
            total = len(results)
            print(f"🧪 Retrieval system test: {passed}/{total} components passed")
        
        return results 