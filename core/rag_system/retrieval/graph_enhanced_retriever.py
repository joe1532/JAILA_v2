#!/usr/bin/env python3
"""
Graph Enhanced Retriever - Implements "Graph-First, Chunk-Second" strategy
Uses graph structure to guide traditional chunk retrieval for optimal results
"""

from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
import json
import logging
import time

from .unified_graph_retriever import UnifiedGraphRetriever, GraphSearchResult
from ..search import SearchEngine
from ..config.database_config import DatabaseConfig

logger = logging.getLogger(__name__)

@dataclass
class EnhancedRetrievalResult:
    """Enhanced retrieval result combining graph and chunk information"""
    # Graph information
    graph_result: Optional[GraphSearchResult]
    
    # Chunk information
    chunk_id: str
    title: str
    text: str
    score: float
    
    # Combined metadata
    source: str  # "graph", "chunk", "hybrid"
    explanation: str
    mapping_method: str  # How chunk was found from graph
    
    # Additional metadata
    metadata: Dict[str, Any]
    law_context: Optional[str] = None
    paragraph_refs: List[str] = None

class GraphEnhancedRetriever:
    """
    Graph Enhanced Retriever implementing Graph-First, Chunk-Second strategy
    
    Process:
    1. Search graph structure for relevant nodes and relations
    2. Use graph results to guide chunk retrieval in traditional database
    3. Combine and rank results with hybrid scoring
    4. Provide explainable results showing graph → chunk mapping
    """
    
    def __init__(self, database_config: Optional[DatabaseConfig] = None, verbose: bool = False):
        """
        Initialize Graph Enhanced Retriever
        
        Args:
            database_config: Database configuration
            verbose: Enable verbose logging
        """
        self.verbose = verbose
        
        # Initialize graph retriever
        self.graph_retriever = UnifiedGraphRetriever(database_config, verbose)
        
        # Initialize traditional search engine
        self.search_engine = SearchEngine(verbose=verbose)
        
        # Mapping cache for performance
        self.chunk_mapping_cache = {}
        
        # Statistics
        self.stats = {
            "total_queries": 0,
            "graph_hits": 0,
            "chunk_hits": 0,
            "hybrid_hits": 0,
            "fallback_hits": 0,
            "mapping_success_rate": 0.0
        }
        
        if verbose:
            logger.info("✅ Graph Enhanced Retriever initialized")
    
    def search(self, query: str, limit: int = 5, max_hops: int = 2, 
               enable_fallback: bool = True) -> List[EnhancedRetrievalResult]:
        """
        Main search method implementing Graph-First, Chunk-Second strategy
        
        Args:
            query: Search query
            limit: Maximum results to return
            max_hops: Maximum hops for graph traversal
            enable_fallback: Enable fallback to pure chunk search
            
        Returns:
            List of EnhancedRetrievalResult with combined graph+chunk information
        """
        start_time = time.time()
        self.stats["total_queries"] += 1
        
        if self.verbose:
            logger.info(f"🔍 Graph Enhanced Search: '{query}'")
        
        try:
            # Step 1: Graph-First Search
            graph_results = self._graph_first_search(query, limit * 2, max_hops)
            
            # Step 2: Chunk-Second Search (guided by graph)
            enhanced_results = []
            
            if graph_results:
                # Use graph results to guide chunk retrieval
                chunk_guided_results = self._chunk_second_search(query, graph_results, limit)
                enhanced_results.extend(chunk_guided_results)
                self.stats["hybrid_hits"] += 1
                
                if self.verbose:
                    logger.info(f"✅ Found {len(chunk_guided_results)} graph-guided results")
            
            # Step 3: INTELLIGENT FALLBACK DETECTION
            # Check if we found the specific paragraph requested
            needs_intelligent_fallback = self._needs_intelligent_fallback(query, enhanced_results)
            
            # Step 4: Fill remaining slots with pure chunk search if needed
            if (len(enhanced_results) < limit and enable_fallback) or needs_intelligent_fallback:
                remaining_slots = limit - len(enhanced_results) if not needs_intelligent_fallback else limit
                fallback_results = self._fallback_chunk_search(query, remaining_slots, enhanced_results)
                
                if needs_intelligent_fallback:
                    # For intelligent fallback, prioritize chunk results over graph results
                    enhanced_results = fallback_results + enhanced_results
                    if self.verbose:
                        logger.info(f"🎯 Intelligent fallback: specific paragraph not found in graph results")
                else:
                    enhanced_results.extend(fallback_results)
                
                if fallback_results:
                    self.stats["fallback_hits"] += 1
                    if self.verbose:
                        logger.info(f"✅ Added {len(fallback_results)} fallback results")
            
            # Step 5: Rank and deduplicate
            final_results = self._rank_and_deduplicate(enhanced_results, query)
            
            query_time = time.time() - start_time
            
            if self.verbose:
                logger.info(f"✅ Graph Enhanced Search completed: {len(final_results)} results in {query_time:.3f}s")
            
            return final_results[:limit]
            
        except Exception as e:
            logger.error(f"❌ Graph Enhanced Search failed: {e}")
            # Emergency fallback to pure chunk search
            return self._emergency_fallback(query, limit)
    
    def _graph_first_search(self, query: str, limit: int, max_hops: int) -> List[GraphSearchResult]:
        """
        Step 1: Search graph structure for relevant nodes and relations
        """
        if self.verbose:
            logger.info(f"📊 Step 1: Graph-First Search")
        
        try:
            # Connect to graph database if needed
            if not self.graph_retriever.connect_to_database():
                logger.warning("⚠️ Could not connect to graph database")
                return []
            
            # Perform graph search
            graph_results = self.graph_retriever.search(query, limit, max_hops)
            
            if graph_results:
                self.stats["graph_hits"] += 1
                if self.verbose:
                    logger.info(f"✅ Graph search found {len(graph_results)} nodes")
                    for i, result in enumerate(graph_results[:3], 1):
                        logger.info(f"   {i}. {result.chunk_id}: {result.title[:50]}... (score: {result.relevance_score:.2f})")
            else:
                if self.verbose:
                    logger.info("ℹ️ No graph results found")
            
            return graph_results
            
        except Exception as e:
            logger.error(f"❌ Graph search failed: {e}")
            return []
    
    def _chunk_second_search(self, query: str, graph_results: List[GraphSearchResult], 
                           limit: int) -> List[EnhancedRetrievalResult]:
        """
        Step 2: Use graph results to guide chunk retrieval
        """
        if self.verbose:
            logger.info(f"📚 Step 2: Chunk-Second Search (guided by {len(graph_results)} graph results)")
        
        enhanced_results = []
        
        for graph_result in graph_results:
            if len(enhanced_results) >= limit:
                break
            
            # CRITICAL FIX: Ensure graph_result is not None and has required attributes
            if not graph_result:
                continue
                
            # Try multiple mapping strategies
            chunk_results = self._map_graph_to_chunks(graph_result, query)
            
            for chunk_result in chunk_results:
                if len(enhanced_results) >= limit:
                    break
                
                # CRITICAL FIX: Check chunk_result is not None
                if not chunk_result:
                    continue
                
                # Create enhanced result combining graph + chunk
                # SAFE attribute access with defaults
                enhanced_result = EnhancedRetrievalResult(
                    graph_result=graph_result,
                    chunk_id=chunk_result.get('chunk_id', ''),
                    title=chunk_result.get('title', ''),
                    text=chunk_result.get('text', ''),
                    score=self._calculate_hybrid_score(graph_result, chunk_result, query),
                    source="hybrid",
                    explanation=f"Found via graph node '{getattr(graph_result, 'chunk_id', 'unknown')}' → chunk mapping",
                    mapping_method=chunk_result.get('mapping_method', 'unknown'),
                    metadata={
                        'graph_score': getattr(graph_result, 'relevance_score', 0.0),
                        'chunk_score': chunk_result.get('score', 0.0),
                        'graph_domain': getattr(graph_result, 'domain', 'unknown'),
                        'graph_entity_type': getattr(graph_result, 'entity_type', 'unknown'),
                        'hop_distance': getattr(graph_result, 'hop_distance', 0)
                    },
                    law_context=getattr(graph_result, 'domain', None),
                    paragraph_refs=self._extract_paragraph_refs(chunk_result.get('text', ''))
                )
                
                enhanced_results.append(enhanced_result)
        
        if self.verbose and enhanced_results:
            logger.info(f"✅ Mapped {len(enhanced_results)} graph results to chunks")
        
        return enhanced_results
    
    def _map_graph_to_chunks(self, graph_result: GraphSearchResult, query: str) -> List[Dict]:
        """
        Map a graph result to corresponding chunks using multiple strategies
        """
        chunk_results = []
        
        # Strategy 1: Direct chunk_id lookup
        if graph_result.chunk_id:
            try:
                direct_chunk = self.search_engine.get_chunk_by_id(graph_result.chunk_id)
                if direct_chunk:
                    direct_chunk['mapping_method'] = 'direct_id'
                    chunk_results.append(direct_chunk)
                    if self.verbose:
                        logger.debug(f"✅ Direct ID mapping: {graph_result.chunk_id}")
            except Exception as e:
                if self.verbose:
                    logger.debug(f"⚠️ Direct ID mapping failed: {e}")
        
        # Strategy 2: Text-based search using graph node content
        if graph_result.title and len(chunk_results) < 2:
            try:
                title_search_results = self.search_engine.search(graph_result.title, limit=2, search_type="keyword")
                if title_search_results:  # Check for None
                    for result in title_search_results:
                        if result:  # Check individual results for None
                            result['mapping_method'] = 'title_search'
                            chunk_results.append(result)
                    
                    if self.verbose and title_search_results:
                        logger.debug(f"✅ Title search mapping: {len(title_search_results)} results")
            except Exception as e:
                if self.verbose:
                    logger.debug(f"⚠️ Title search failed: {e}")
        
        # Strategy 3: Semantic search using graph node text
        if graph_result.text and len(chunk_results) < 3:
            try:
                # Use first 200 chars of graph text for semantic search
                search_text = graph_result.text[:200] + "..."
                semantic_results = self.search_engine.semantic_search(search_text, limit=2)
                if semantic_results:  # Check for None
                    for result in semantic_results:
                        if result:  # Check individual results for None
                            result['mapping_method'] = 'semantic_search'
                            chunk_results.append(result)
                    
                    if self.verbose and semantic_results:
                        logger.debug(f"✅ Semantic mapping: {len(semantic_results)} results")
            except Exception as e:
                if self.verbose:
                    logger.debug(f"⚠️ Semantic search failed: {e}")
        
        # Strategy 4: Paragraph-specific search if graph result is a paragraph
        if graph_result.entity_type == 'paragraf' and graph_result.chunk_id.startswith('§'):
            try:
                para_results = self.search_engine.paragraph_search(graph_result.chunk_id, limit=1)
                if para_results:  # Check for None
                    for result in para_results:
                        if result:  # Check individual results for None
                            result['mapping_method'] = 'paragraph_search'
                            chunk_results.append(result)
                    
                    if self.verbose and para_results:
                        logger.debug(f"✅ Paragraph mapping: {len(para_results)} results")
            except Exception as e:
                if self.verbose:
                    logger.debug(f"⚠️ Paragraph search failed: {e}")
        
        # Remove duplicates based on chunk_id
        seen_chunks = set()
        unique_results = []
        for result in chunk_results:
            if result:  # Check for None results
                chunk_id = result.get('chunk_id', '')
                if chunk_id and chunk_id not in seen_chunks:
                    seen_chunks.add(chunk_id)
                    unique_results.append(result)
        
        return unique_results[:3]  # Limit to top 3 mappings per graph result
    
    def _fallback_chunk_search(self, query: str, limit: int, 
                             existing_results: List[EnhancedRetrievalResult]) -> List[EnhancedRetrievalResult]:
        """
        Step 3: Fallback to pure chunk search for remaining slots
        """
        if self.verbose:
            logger.info(f"🔄 Step 3: Fallback chunk search for {limit} additional results")
        
        # Get existing chunk_ids to avoid duplicates
        existing_chunk_ids = {result.chunk_id for result in existing_results if result and result.chunk_id}
        
        try:
            # Perform traditional search
            chunk_results = self.search_engine.search(query, limit=limit * 2, search_type="auto")
            
            # CRITICAL FIX: Check for None results from search engine
            if not chunk_results:
                if self.verbose:
                    logger.info("ℹ️ No results from fallback chunk search")
                return []
            
            fallback_results = []
            for chunk_result in chunk_results:
                if not chunk_result:  # CRITICAL FIX: Skip None results
                    continue
                    
                chunk_id = chunk_result.get('chunk_id', '')
                
                # Skip duplicates
                if chunk_id in existing_chunk_ids:
                    continue
                
                if len(fallback_results) >= limit:
                    break
                
                # CRITICAL FIX: Safe creation of enhanced result
                enhanced_result = EnhancedRetrievalResult(
                    graph_result=None,
                    chunk_id=chunk_id,
                    title=chunk_result.get('title', ''),
                    text=chunk_result.get('text', ''),
                    score=chunk_result.get('score', 0.0),
                    source="chunk_fallback",
                    explanation="Pure chunk search fallback",
                    mapping_method="traditional_search",
                    metadata=chunk_result if chunk_result else {},
                    law_context=None,
                    paragraph_refs=self._extract_paragraph_refs(chunk_result.get('text', ''))
                )
                
                fallback_results.append(enhanced_result)
                existing_chunk_ids.add(chunk_id)
            
            if self.verbose and fallback_results:
                logger.info(f"✅ Fallback found {len(fallback_results)} additional chunks")
            
            return fallback_results
            
        except Exception as e:
            logger.error(f"❌ Fallback chunk search failed: {e}")
            return []
    
    def _calculate_hybrid_score(self, graph_result: GraphSearchResult, 
                              chunk_result: Dict, query: str) -> float:
        """
        Calculate hybrid score combining graph relevance and chunk relevance
        """
        # Base scores
        graph_score = graph_result.relevance_score
        chunk_score = chunk_result.get('score', 0.5)
        
        # Weighted combination (graph gets higher weight)
        hybrid_score = (graph_score * 0.6) + (chunk_score * 0.4)
        
        # Boost for centrality
        if graph_result.centrality_score > 0.5:
            hybrid_score += 0.1
        
        # Boost for direct mapping
        mapping_method = chunk_result.get('mapping_method', '')
        if mapping_method == 'direct_id':
            hybrid_score += 0.15
        elif mapping_method == 'paragraph_search':
            hybrid_score += 0.1
        
        # Penalty for hop distance
        hybrid_score -= graph_result.hop_distance * 0.05
        
        return min(1.0, max(0.0, hybrid_score))
    
    def _rank_and_deduplicate(self, results: List[EnhancedRetrievalResult], 
                            query: str) -> List[EnhancedRetrievalResult]:
        """
        Rank results and remove duplicates
        """
        # Remove duplicates based on chunk_id
        seen_chunks = set()
        unique_results = []
        
        for result in results:
            if result.chunk_id and result.chunk_id not in seen_chunks:
                seen_chunks.add(result.chunk_id)
                unique_results.append(result)
        
        # Fix: Ensure all scores are floats for proper sorting
        for result in unique_results:
            try:
                # Convert score to float if it's a string
                if isinstance(result.score, str):
                    result.score = float(result.score)
                elif result.score is None:
                    result.score = 0.0
                elif not isinstance(result.score, (int, float)):
                    result.score = 0.0
            except (ValueError, TypeError):
                result.score = 0.0  # Default score if conversion fails
        
        # Sort by hybrid score (descending)
        unique_results.sort(key=lambda x: x.score, reverse=True)
        
        return unique_results
    
    def _extract_paragraph_refs(self, text: str) -> List[str]:
        """Extract paragraph references from text"""
        import re
        if not text:
            return []
        
        pattern = r'§\s*(\d+[A-Z]*)'
        matches = re.findall(pattern, text)
        return [f"§{match}" for match in matches]
    
    def _emergency_fallback(self, query: str, limit: int) -> List[EnhancedRetrievalResult]:
        """Emergency fallback to pure chunk search"""
        logger.warning("⚠️ Using emergency fallback to pure chunk search")
        
        try:
            chunk_results = self.search_engine.search(query, limit=limit, search_type="auto")
            
            # Fix: Check for None results from search engine
            if not chunk_results:
                logger.warning("⚠️ Emergency fallback: No results from search engine")
                return []
            
            fallback_results = []
            for chunk_result in chunk_results:
                if not chunk_result:  # Skip None results
                    continue
                    
                enhanced_result = EnhancedRetrievalResult(
                    graph_result=None,
                    chunk_id=chunk_result.get('chunk_id', ''),
                    title=chunk_result.get('title', ''),
                    text=chunk_result.get('text', ''),
                    score=chunk_result.get('score', 0.0),
                    source="emergency_fallback",
                    explanation="Emergency fallback - graph search unavailable",
                    mapping_method="emergency_search",
                    metadata=chunk_result
                )
                fallback_results.append(enhanced_result)
            
            return fallback_results
            
        except Exception as e:
            logger.error(f"❌ Emergency fallback failed: {e}")
            return []
    
    def explain_result(self, result: EnhancedRetrievalResult) -> str:
        """Generate detailed explanation for a result"""
        explanation_parts = []
        
        explanation_parts.append(f"📄 Result: {result.chunk_id}")
        explanation_parts.append(f"📊 Score: {result.score:.3f} (Source: {result.source})")
        explanation_parts.append(f"🔍 Mapping: {result.mapping_method}")
        explanation_parts.append(f"💡 Explanation: {result.explanation}")
        
        if result.graph_result:
            explanation_parts.append(f"📈 Graph Info:")
            explanation_parts.append(f"   - Node: {result.graph_result.chunk_id} ({result.graph_result.entity_type})")
            explanation_parts.append(f"   - Domain: {result.graph_result.domain}")
            explanation_parts.append(f"   - Graph Score: {result.graph_result.relevance_score:.3f}")
            explanation_parts.append(f"   - Centrality: {result.graph_result.centrality_score:.3f}")
            explanation_parts.append(f"   - Hops: {result.graph_result.hop_distance}")
        
        if result.paragraph_refs:
            explanation_parts.append(f"📋 References: {', '.join(result.paragraph_refs)}")
        
        return "\n".join(explanation_parts)
    
    def get_stats(self) -> Dict:
        """Get retrieval statistics"""
        total = self.stats["total_queries"]
        if total > 0:
            self.stats["mapping_success_rate"] = (
                (self.stats["graph_hits"] + self.stats["hybrid_hits"]) / total
            )
        
        return self.stats.copy()

    def _needs_intelligent_fallback(self, query: str, enhanced_results: List[EnhancedRetrievalResult]) -> bool:
        """
        Detect if we need intelligent fallback when graph finds related but not specific paragraphs
        
        Args:
            query: Original search query
            enhanced_results: Results from graph-guided search
            
        Returns:
            True if intelligent fallback needed
        """
        import re
        
        # Extract specific paragraph references from query
        query_lower = query.lower()
        specific_paragraph_pattern = r'§\s*(\d+\s*[a-z]*)\s*(?:,\s*stk\.?\s*(\d+))?'
        matches = re.findall(specific_paragraph_pattern, query_lower, re.IGNORECASE)
        
        if not matches:
            return False  # No specific paragraph requested
        
        # Check if we're looking for a specific paragraph
        for para_num, stk_num in matches:
            # Clean up the paragraph number (remove spaces)
            para_clean = re.sub(r'\s+', '', para_num)
            
            # Construct expected paragraph IDs
            if stk_num:
                expected_ids = [
                    f"§{para_clean}_stk{stk_num}",
                    f"§{para_clean}, stk. {stk_num}",
                    f"§ {para_num}, stk. {stk_num}",
                    f"§{para_clean}A_stk{stk_num}" if para_clean.isdigit() else None
                ]
            else:
                expected_ids = [
                    f"§{para_clean}",
                    f"§ {para_num}",
                    f"§{para_clean}A" if para_clean.isdigit() else None
                ]
            
            # Remove None values
            expected_ids = [eid for eid in expected_ids if eid]
            
            # Check if any of our results match the specific request
            found_specific = False
            for result in enhanced_results:
                chunk_id = result.chunk_id
                title = result.title.lower()
                text = result.text[:200].lower()  # Check first 200 chars
                
                # Check chunk_id for exact match
                for expected_id in expected_ids:
                    if (expected_id.lower() in chunk_id.lower() or 
                        expected_id.lower() in title or
                        expected_id.lower() in text):
                        found_specific = True
                        break
                
                if found_specific:
                    break
            
            if not found_specific:
                if self.verbose:
                    logger.info(f"🎯 Specific paragraph '{para_num}' (stk.{stk_num if stk_num else 'all'}) not found in graph results")
                    logger.info(f"   Expected IDs: {expected_ids}")
                    logger.info(f"   Found: {[r.chunk_id for r in enhanced_results[:3]]}")
                return True
        
        return False


def demo_graph_enhanced_retriever():
    """Demo function to test Graph Enhanced Retriever"""
    print("🧪 Testing Graph Enhanced Retriever")
    
    retriever = GraphEnhancedRetriever(verbose=True)
    
    # Test queries
    test_queries = [
        "§2 ligningsloven",
        "Hvad betyder ligningslovens §16?",
        "koordination mellem paragraffer",
        "afsnit I ligningsloven"
    ]
    
    for query in test_queries:
        print(f"\n🔍 Testing: '{query}'")
        results = retriever.search(query, limit=3)
        
        for i, result in enumerate(results, 1):
            print(f"\n   {i}. {result.chunk_id}: {result.title[:50]}...")
            print(f"      Score: {result.score:.3f} | Source: {result.source}")
            print(f"      Method: {result.mapping_method}")
            print(f"      {result.explanation}")
    
    # Print statistics
    print(f"\n📊 Statistics:")
    stats = retriever.get_stats()
    for key, value in stats.items():
        print(f"   {key}: {value}")


if __name__ == "__main__":
    demo_graph_enhanced_retriever()