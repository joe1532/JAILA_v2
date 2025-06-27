#!/usr/bin/env python3
"""
Fix Graph Enhanced Retriever to add intelligent fallback
when specific paragraphs are requested but not found in graph results
"""

def create_intelligent_fallback_method():
    """Create the _needs_intelligent_fallback method"""
    
    method_code = '''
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
        specific_paragraph_pattern = r'§\\s*(\\d+\\s*[a-z]*)\\s*(?:,\\s*stk\\.?\\s*(\\d+))?'
        matches = re.findall(specific_paragraph_pattern, query_lower, re.IGNORECASE)
        
        if not matches:
            return False  # No specific paragraph requested
        
        # Check if we're looking for a specific paragraph
        for para_num, stk_num in matches:
            # Clean up the paragraph number (remove spaces)
            para_clean = re.sub(r'\\s+', '', para_num)
            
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
    '''
    
    return method_code

def create_updated_search_method():
    """Create the updated search method with intelligent fallback"""
    
    method_code = '''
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
    '''
    
    return method_code

if __name__ == "__main__":
    print("🔧 GRAPH ENHANCED RETRIEVER FALLBACK FIX")
    print("=" * 50)
    print()
    print("PROBLEM:")
    print("Graph Enhanced RAG finds related paragraphs (§33D, §33F, §33H)")
    print("but NOT the specific one requested (§33A_stk1)")
    print("System should fallback to chunk search in this case!")
    print()
    print("SOLUTION:")
    print("Add intelligent fallback detection:")
    print("1. Extract specific paragraph from query")
    print("2. Check if found in graph results")  
    print("3. If not found → trigger chunk search fallback")
    print()
    print("METHODS TO ADD:")
    print("- _needs_intelligent_fallback() - Detect specific paragraph requests")
    print("- Updated search() method with intelligent fallback logic")
    print()
    print("🎯 This fix will solve the § 33 A retrieval issue!") 