#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Debug Enhanced Graph Retriever results for comparison query
"""

import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

def debug_enhanced_graph_results():
    """Debug what Enhanced Graph Retriever returns for the comparison query"""
    
    print("🔍 Debugging Enhanced Graph Retriever results...")
    
    try:
        from core.retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2
        from core.search.search_strategies import SearchContext
        
        # Initialize Enhanced Graph Retriever
        retriever = EnhancedGraphRetrieverV2()
        print("✅ Enhanced Graph Retriever initialized")
        
        # Test query
        query = "hvad er forskellen på kildeskattelovens § 1, stk. 1, nr. 1 og kildeskattelovens § 7, stk. 1?"
        
        # Create search context
        context = SearchContext(
            original_query=query,
            complexity="COMPLEX",
            legal_entities=["kildeskatteloven", "§ 1", "§ 7"],
            requires_multihop=True
        )
        
        print(f"\n🔎 Testing query: {query}")
        print(f"🎯 Search context: complexity={context.complexity}, entities={context.legal_entities}")
        
        # Perform search
        results = retriever.enhanced_graph_search(query, context)
        
        print(f"\n📊 Enhanced Graph Retriever returned {len(results)} results:")
        
        for i, result in enumerate(results[:5], 1):  # Show first 5 results
            print(f"\n{i}. RESULT:")
            print(f"   Chunk ID: {result.chunk_id}")
            print(f"   Entity ID: {result.entity_id}")
            print(f"   Content length: {len(result.content)} chars")
            print(f"   Granularity: {result.granularity_level}")
            print(f"   Relevance: {result.relevance_score}")
            print(f"   Search strategy: Enhanced Graph v2")
            
            # Show content preview
            content_preview = result.content[:300] + "..." if len(result.content) > 300 else result.content
            print(f"   Content preview:")
            print(f"   {content_preview}")
            print("-" * 80)
        
        # Check if any results are about skattefritagelser (wrong!)
        wrong_results = []
        for i, result in enumerate(results):
            if "skattefritagelse" in result.content.lower() or "fritaget" in result.content.lower():
                wrong_results.append((i, result))
        
        if wrong_results:
            print(f"\n⚠️ FOUND {len(wrong_results)} INCORRECT RESULTS about skattefritagelser:")
            for i, (idx, result) in enumerate(wrong_results[:3], 1):
                print(f"\n{i}. Wrong result #{idx}:")
                print(f"   Chunk ID: {result.chunk_id}")
                print(f"   Entity ID: {result.entity_id}")
                print(f"   Content: {result.content[:200]}...")
                print("-" * 40)
        
        # Check for correct results about skattepligt
        correct_results = []
        for i, result in enumerate(results):
            if "skattepligt" in result.content.lower() and "kildeskat" in result.content.lower():
                correct_results.append((i, result))
        
        if correct_results:
            print(f"\n✅ FOUND {len(correct_results)} POTENTIALLY CORRECT RESULTS about skattepligt:")
            for i, (idx, result) in enumerate(correct_results[:3], 1):
                print(f"\n{i}. Correct result #{idx}:")
                print(f"   Chunk ID: {result.chunk_id}")
                print(f"   Entity ID: {result.entity_id}")
                print(f"   Content: {result.content[:200]}...")
                print("-" * 40)
        
        return True
        
    except Exception as e:
        print(f"❌ Debug failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    debug_enhanced_graph_results() 