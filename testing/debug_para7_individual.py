#!/usr/bin/env python3
"""
Debug § 7 individual search specifically
"""

from core.retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2
import logging

# Enable detailed logging
logging.basicConfig(level=logging.INFO)

def debug_para7_individual():
    """Debug why § 7 individual search doesn't find legal documents"""
    print("🔍 DEBUGGING § 7 INDIVIDUAL SEARCH")
    print("=" * 60)
    
    retriever = EnhancedGraphRetrieverV2()
    if not retriever.connect_to_database():
        print("❌ Cannot connect")
        return False
    
    query = "§ 7"
    print(f"Testing query: '{query}'")
    print("-" * 40)
    
    # Step 1: Test entity detection
    entities = retriever._detect_target_entities(query)
    print(f"🎯 Detected entities: {entities}")
    
    # Step 2: Test _search_legal_document_class directly
    print(f"\n🏛️ Testing _search_legal_document_class directly:")
    legal_results = retriever._search_legal_document_class(query, entities)
    print(f"Legal results: {len(legal_results)}")
    for result in legal_results:
        print(f"  - {result.get('chunk_id', 'N/A')}: {result.get('paragraph', 'N/A')}")
    
    # Step 3: Test full enhanced_graph_search
    print(f"\n🔍 Testing full enhanced_graph_search:")
    full_results = retriever.enhanced_graph_search(query)
    print(f"Full results: {len(full_results)}")
    
    legal_count = 0
    enhanced_count = 0
    
    for result in full_results:
        chunk_id = result.chunk_id
        if "_LL" in chunk_id:
            enhanced_count += 1
            source = "Enhanced"
        elif len(chunk_id) == 36 and "-" in chunk_id:
            legal_count += 1
            source = "Legal"
        else:
            source = "Unknown"
        
        print(f"  - {chunk_id} ({source})")
    
    print(f"\nBreakdown: {legal_count} legal + {enhanced_count} enhanced")
    
    if legal_count == 0 and len(legal_results) > 0:
        print("⚠️ ISSUE: _search_legal_document_class found results but they disappeared!")
        print("This suggests filtering or ranking removes legal documents")
    
    return legal_count > 0

if __name__ == "__main__":
    debug_para7_individual() 