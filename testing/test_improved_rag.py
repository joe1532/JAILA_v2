#!/usr/bin/env python3
"""Test improved RAG with law-aware document filtering"""

def test_kildeskatteloven_comparison():
    """Test the specific query that was problematic"""
    try:
        from core.search.search_orchestrator import SearchEngine
        from core.orchestrator import RAGOrchestrator, RAGConfig
        
        engine = SearchEngine(verbose=False)
        config = RAGConfig(verbose=True, enable_query_decomposition=True)
        orchestrator = RAGOrchestrator(engine, config)
        
        # Test the EXACT comparison query that was failing
        query = "hvad er forskellen på kildeskattelovens § 1, stk. 1, nr. 1 og kildeskattelovens § 7, stk. 1?"
        print(f"🧪 Testing improved RAG: {query}")
        print("=" * 80)
        
        response = orchestrator.process_query(query)
        
        print(f"\n🎯 RESULTS:")
        print(f"Decomposition Used: {response.decomposition_used}")
        print(f"Strategy: {response.metadata.get('decomposition_plan', {}).get('strategy', 'N/A')}")
        print(f"Subqueries: {len(response.metadata.get('decomposition_plan', {}).get('subqueries', []))}")
        print(f"Documents Found: {response.document_count}")
        print(f"Confidence: {response.confidence:.2f}")
        
        print(f"\n📚 SOURCES:")
        for i, doc in enumerate(response.sources, 1):
            title = doc.get("title", "Unknown")
            paragraph = doc.get("paragraph", "")
            stk = doc.get("stk", "")
            score = doc.get("rag_score", 0)
            print(f"{i}. {title} {paragraph} {stk} (score: {score:.3f})")
        
        # Check if we got the right documents
        kildeskatteloven_docs = [
            doc for doc in response.sources 
            if "kildeskatteloven" in doc.get("title", "").lower()
        ]
        
        print(f"\n✅ Kildeskatteloven documents: {len(kildeskatteloven_docs)}/{len(response.sources)}")
        
        # Check for unwanted aktieavancebeskatningsloven docs
        abl_docs = [
            doc for doc in response.sources 
            if "aktieavancebeskatning" in doc.get("title", "").lower()
        ]
        
        if abl_docs:
            print(f"⚠️ Still found Aktieavancebeskatningsloven docs: {len(abl_docs)}")
        else:
            print(f"✅ No unwanted Aktieavancebeskatningsloven docs!")
        
        print(f"\n⏱️ Response time: {response.response_time:.3f}s")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_kildeskatteloven_comparison() 