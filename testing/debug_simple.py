#!/usr/bin/env python3
"""
Simplified debug: Why do documents disappear in RAG?
"""

import weaviate
from core.retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2

def test_direct_vs_enhanced():
    """Compare direct Weaviate vs Enhanced Graph Retriever"""
    print("🔍 DIRECT VS ENHANCED GRAPH COMPARISON")
    print("=" * 60)
    
    # Test 1: Direct Weaviate
    print("\n1️⃣ DIRECT WEAVIATE SEARCH")
    try:
        client = weaviate.Client('http://localhost:8080')
        
        for para in ["§ 1", "§ 7"]:
            result = client.query.get("LegalDocument", ["chunk_id", "text", "paragraph"]).with_where({
                "path": ["paragraph"],
                "operator": "Equal",
                "valueText": para
            }).with_limit(3).do()
            
            docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
            print(f"{para}: {len(docs)} documents")
            for doc in docs:
                print(f"  ✓ {doc.get('chunk_id', 'N/A')}")
                
    except Exception as e:
        print(f"❌ Direct search failed: {e}")
        return False
    
    # Test 2: Enhanced Graph Retriever
    print("\n2️⃣ ENHANCED GRAPH RETRIEVER")
    try:
        retriever = EnhancedGraphRetrieverV2()
        if not retriever.connect_to_database():
            print("❌ Cannot connect")
            return False
        
        for para in ["§ 1", "§ 7"]:
            results = retriever.enhanced_graph_search(para)
            print(f"{para}: {len(results)} documents")
            for result in results:
                print(f"  ✓ {result.chunk_id}")
        
        # Test comparison query
        print(f"\nComparison: 'forskellen § 1 § 7'")
        comp_results = retriever.enhanced_graph_search("forskellen § 1 § 7")
        print(f"Results: {len(comp_results)}")
        
        # Check what paragraphs are found
        found_paras = {}
        for result in comp_results:
            # Extract paragraph from chunk_id or content
            if "§1" in result.chunk_id or "§ 1" in result.content:
                found_paras["§1"] = found_paras.get("§1", 0) + 1
            if "§7" in result.chunk_id or "§ 7" in result.content:
                found_paras["§7"] = found_paras.get("§7", 0) + 1
        
        print(f"Paragraph breakdown: {found_paras}")
        
        for result in comp_results:
            print(f"  ✓ {result.chunk_id}: {result.content[:30]}...")
                
    except Exception as e:
        print(f"❌ Enhanced search failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

def test_performance_issue():
    """Test why database operations hang"""
    print("\n3️⃣ PERFORMANCE ANALYSIS")
    print("=" * 40)
    
    try:
        import time
        client = weaviate.Client('http://localhost:8080')
        
        # Test simple query speed
        start = time.time()
        result = client.query.get("LegalDocument", ["chunk_id"]).with_limit(1).do()
        simple_time = time.time() - start
        print(f"Simple query: {simple_time:.3f}s")
        
        # Test semantic query speed  
        start = time.time()
        result = client.query.get("LegalDocument", ["chunk_id", "text"]).with_near_text({
            "concepts": ["kildeskat"]
        }).with_limit(5).do()
        semantic_time = time.time() - start
        print(f"Semantic query: {semantic_time:.3f}s")
        
        # Test complex query
        start = time.time()
        result = client.query.get("LegalDocument", ["chunk_id", "text", "paragraph"]).with_near_text({
            "concepts": ["forskellen", "sammenligning"]
        }).with_where({
            "path": ["paragraph"],
            "operator": "Like",
            "valueText": "*§*"
        }).with_limit(10).do()
        complex_time = time.time() - start
        print(f"Complex query: {complex_time:.3f}s")
        
        if complex_time > 5.0:
            print("⚠️ Complex queries are slow - this may cause hanging!")
        
        return True
        
    except Exception as e:
        print(f"❌ Performance test failed: {e}")
        return False

if __name__ == "__main__":
    print("🎯 SIMPLIFIED DEBUG")
    print("=" * 50)
    
    test1 = test_direct_vs_enhanced()
    test2 = test_performance_issue()
    
    print("\n" + "=" * 50)
    print("📊 RESULTS:")
    print(f"  Direct vs Enhanced: {'✅' if test1 else '❌'}")
    print(f"  Performance: {'✅' if test2 else '❌'}")
    
    if not test1:
        print("\n⚠️ ISSUE: Enhanced Graph Retriever not finding same data as direct search!")
    if not test2:
        print("\n⚠️ ISSUE: Performance problems detected!") 