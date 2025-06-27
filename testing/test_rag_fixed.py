#!/usr/bin/env python3
"""
Test complete RAG system with improved fallback
"""

from core.retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2

def test_complete_comparison_query():
    """Test the complete comparison query"""
    print("🎯 COMPLETE RAG TEST - COMPARISON QUERY")
    print("=" * 60)
    
    retriever = EnhancedGraphRetrieverV2()
    if not retriever.connect_to_database():
        print("❌ Cannot connect")
        return False
    
    query = "hvad er forskellen på kildeskattelovens § 1, stk. 1, nr. 1 og kildeskattelovens § 7, stk. 1?"
    
    print(f"Query: {query}")
    print("-" * 60)
    
    results = retriever.enhanced_graph_search(query)
    
    print(f"📊 RESULTS: {len(results)} documents found")
    
    # Analyze sources
    enhanced_docs = 0
    legal_docs = 0
    para_1_docs = 0  
    para_7_docs = 0
    
    for result in results:
        chunk_id = result.chunk_id
        content = result.content
        
        # Count by source
        if "_LL" in chunk_id:
            enhanced_docs += 1
            source = "Enhanced"
        elif len(chunk_id) == 36 and "-" in chunk_id:
            legal_docs += 1
            source = "Legal"
        else:
            source = "Unknown"
        
        # Count by paragraph
        if "§ 1" in content or "§1" in content:
            para_1_docs += 1
        if "§ 7" in content or "§7" in content:
            para_7_docs += 1
        
        print(f"  ✓ {chunk_id[:15]}... ({source})")
        print(f"    Content: {content[:80]}...")
        print(f"    Score: {result.relevance_score:.3f}")
        print()
    
    print(f"📈 BREAKDOWN:")
    print(f"  Enhanced Graph docs: {enhanced_docs}")
    print(f"  Legal Document docs: {legal_docs}")
    print(f"  § 1 coverage: {para_1_docs}")
    print(f"  § 7 coverage: {para_7_docs}")
    
    # Success criteria
    success = (
        len(results) > 0 and  # Found documents
        legal_docs > 0 and    # Found real legal documents (not just fake ones)
        para_1_docs > 0 and   # Found § 1 content
        para_7_docs > 0       # Found § 7 content
    )
    
    print(f"\n{'✅ SUCCESS' if success else '❌ FAILED'}: Comparison query test")
    
    return success

def test_individual_paragraphs():
    """Test individual paragraph searches"""
    print(f"\n🔍 INDIVIDUAL PARAGRAPH TESTS")
    print("=" * 50)
    
    retriever = EnhancedGraphRetrieverV2()
    if not retriever.connect_to_database():
        return False
    
    success_count = 0
    
    for para in ["§ 1", "§ 7"]:
        print(f"\nTesting: {para}")
        results = retriever.enhanced_graph_search(para)
        
        legal_docs = sum(1 for r in results if len(r.chunk_id) == 36 and "-" in r.chunk_id)
        enhanced_docs = sum(1 for r in results if "_LL" in r.chunk_id)
        
        print(f"  Results: {len(results)} total ({legal_docs} legal + {enhanced_docs} enhanced)")
        
        if legal_docs > 0:  # Success if we found real legal documents
            success_count += 1
            print(f"  ✅ Found real legal documents")
        else:
            print(f"  ❌ Only found fake enhanced documents")
    
    return success_count == 2

if __name__ == "__main__":
    print("🎯 COMPLETE RAG SYSTEM TEST")
    print("=" * 70)
    
    test1 = test_complete_comparison_query()
    test2 = test_individual_paragraphs()
    
    print("\n" + "=" * 70)
    print("📊 FINAL RESULTS:")
    print(f"  Comparison query: {'✅' if test1 else '❌'}")
    print(f"  Individual searches: {'✅' if test2 else '❌'}")
    
    if test1 and test2:
        print("\n🎉 RAG SYSTEM FULLY WORKING!")
        print("Enhanced Graph Retriever v2 successfully finds real legal documents!")
    else:
        print("\n⚠️ RAG system still has issues - needs more debugging") 