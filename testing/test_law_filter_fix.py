#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test the law filter fix directly
"""

import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

def test_law_filter_fix():
    """Test if the law filter fix works correctly"""
    
    print("🔍 Testing law filter fix...")
    
    try:
        from core.retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2
        from core.search import SearchContext
        
        retriever = EnhancedGraphRetrieverV2()
        
        query = "kildeskattelovens § 7, stk. 1"
        
        # Test law filter detection
        law_filter = retriever._detect_law_filter(query)
        print(f"📋 Detected law filter: '{law_filter}'")
        
        # Create search context
        context = SearchContext(
            original_query=query,
            complexity="COMPLEX",
            legal_entities=['kildeskatteloven', '§ 7'],
            requires_multihop=True,
            detected_law=law_filter,
            search_strategy="enhanced_graph"
        )
        
        # Test enhanced graph search
        print(f"\n🔍 Testing enhanced graph search with law filter...")
        results = retriever.enhanced_graph_search(query, context)
        
        print(f"📊 Results returned: {len(results)}")
        
        # Check each result
        for i, result in enumerate(results[:5], 1):
            chunk_id = result.chunk_id if hasattr(result, 'chunk_id') else 'N/A'
            content = result.content if hasattr(result, 'content') else 'N/A'
            content_preview = content[:100] + "..." if len(content) > 100 else content
            
            print(f"\n{i}. Result:")
            print(f"   Chunk ID: {chunk_id}")
            print(f"   Content: {content_preview}")
            
            # Check if this is the wrong §7_LL result
            if chunk_id == "§7_LL":
                print(f"   ❌ STILL GETTING WRONG RESULT! This should be filtered out!")
            elif "skattefritagelser" in content.lower():
                print(f"   ❌ WRONG CONTENT! This talks about skattefritagelser (tax exemptions)")
            elif "skattepligt" in content.lower():
                print(f"   ✅ CORRECT! This talks about skattepligt (tax liability)")
            else:
                print(f"   ⚠️  Uncertain content")
        
        # Test if the fix correctly prioritizes LegalDocument
        print(f"\n🔍 Testing law-specific prioritization...")
        
        # This should only use LegalDocument since law filter is detected
        target_entities = retriever._detect_target_entities(query)
        relation_types = retriever._detect_relation_types(query)
        
        primary_results = retriever._primary_graph_search(query, target_entities, relation_types)
        
        print(f"📊 Primary search results: {len(primary_results)}")
        
        for i, result in enumerate(primary_results[:3], 1):
            chunk_id = result.get('chunk_id', 'N/A')
            content = result.get('content', '')
            law_name = result.get('law_name', 'N/A')
            
            print(f"{i}. {chunk_id}: law='{law_name}', content='{content[:60]}...'")
            
            if chunk_id == "§7_LL":
                print(f"   ❌ BUG! §7_LL still appearing despite law filter!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_law_filter_fix() 