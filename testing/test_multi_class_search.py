#!/usr/bin/env python3
"""
Test multi-class search specifically for kildeskat queries
"""

from core.retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2
import logging

# Enable detailed logging
logging.basicConfig(level=logging.INFO)

def test_kildeskat_multi_class():
    """Test the specific kildeskat comparison query that fails"""
    print("🔍 TESTING KILDESKAT MULTI-CLASS SEARCH")
    print("=" * 60)
    
    retriever = EnhancedGraphRetrieverV2()
    if not retriever.connect_to_database():
        print("❌ Cannot connect to database")
        return False
    
    # Test the exact query that fails
    query = "hvad er forskellen på kildeskattelovens § 1, stk. 1, nr. 1 og kildeskattelovens § 7, stk. 1?"
    
    print(f"Query: {query}")
    print("-" * 60)
    
    # Test entity detection
    entities = retriever._detect_target_entities(query)
    print(f"🎯 Detected entities: {entities}")
    
    # Test relation detection  
    relations = retriever._detect_relation_types(query)
    print(f"🔗 Detected relations: {relations}")
    
    # Test full search
    print(f"\n🔍 Full Enhanced Graph Search:")
    results = retriever.enhanced_graph_search(query)
    
    print(f"Total results: {len(results)}")
    
    # Analyze results by source
    source_breakdown = {}
    for result in results:
        # Try to determine source class from chunk_id format
        if hasattr(result, 'chunk_id'):
            chunk_id = result.chunk_id
            if "_LL" in chunk_id:
                source = "EnhancedGraphDocument"
            elif len(chunk_id) == 36 and "-" in chunk_id:  # UUID format
                source = "LegalDocument"
            else:
                source = "Unknown"
            
            source_breakdown[source] = source_breakdown.get(source, 0) + 1
            
            print(f"  ✓ [{result.entity_id if hasattr(result, 'entity_id') else 'N/A'}] {chunk_id}")
            print(f"     Content: {result.content[:50]}...")
            print(f"     Score: {result.relevance_score if hasattr(result, 'relevance_score') else 'N/A'}")
            print(f"     Source: {source}")
            print()
    
    print(f"📊 Source breakdown: {source_breakdown}")
    
    # Check if we're getting both § 1 and § 7 data
    para_breakdown = {}
    for result in results:
        content_lower = result.content.lower()
        if "§ 1" in result.content or "§1" in result.content:
            para_breakdown["§1"] = para_breakdown.get("§1", 0) + 1
        if "§ 7" in result.content or "§7" in result.content:
            para_breakdown["§7"] = para_breakdown.get("§7", 0) + 1
    
    print(f"📊 Paragraph breakdown: {para_breakdown}")
    
    # Test individual paragraph searches
    print(f"\n🔍 Individual Paragraph Tests:")
    for para in ["§ 1", "§ 7"]:
        print(f"\nTesting: {para}")
        para_results = retriever.enhanced_graph_search(para)
        print(f"  Results: {len(para_results)}")
        for result in para_results:
            chunk_id = result.chunk_id
            if "_LL" in chunk_id:
                source = "Enhanced"
            elif len(chunk_id) == 36 and "-" in chunk_id:
                source = "Legal"
            else:
                source = "Unknown"
            print(f"    - {chunk_id} ({source})")
    
    return len(results) > 0

def test_keyword_fallback():
    """Test keyword fallback specifically"""
    print(f"\n🔧 TESTING KEYWORD FALLBACK")
    print("=" * 50)
    
    retriever = EnhancedGraphRetrieverV2()
    if not retriever.connect_to_database():
        return False
    
    # Test direct method call
    try:
        legal_results = retriever._search_legal_document_class("kildeskatteloven § 1", ["§ 1"])
        print(f"Direct _search_legal_document_class results: {len(legal_results)}")
        for result in legal_results[:3]:
            print(f"  - {result.get('chunk_id', 'N/A')}: {result.get('content', '')[:40]}...")
        
        return len(legal_results) > 0
        
    except Exception as e:
        print(f"❌ Keyword fallback test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🎯 MULTI-CLASS SEARCH TEST")
    print("=" * 70)
    
    test1 = test_kildeskat_multi_class()
    test2 = test_keyword_fallback()
    
    print("\n" + "=" * 70)
    print("📊 TEST RESULTS:")
    print(f"  Multi-class search: {'✅' if test1 else '❌'}")
    print(f"  Keyword fallback: {'✅' if test2 else '❌'}")
    
    if test1 and test2:
        print("\n🎉 Multi-class search working correctly!")
    else:
        print("\n⚠️ Issues detected - Enhanced Graph Retriever needs fixes") 