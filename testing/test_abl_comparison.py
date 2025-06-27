#!/usr/bin/env python3
"""Test ABL § 19 B vs § 19 C comparison with RAG vs normal search"""

def test_abl_comparison():
    """Compare normal search vs RAG for ABL § 19 B vs § 19 C"""
    try:
        from core.search.search_orchestrator import SearchEngine
        from core.orchestrator import RAGOrchestrator, RAGConfig
        
        query = "hvad er forskellen på aktieavancebeskatningslovens § 19 B, stk. 1 og aktieavancebeskatningslovens § 19 C, stk. 1?"
        
        print(f"🧪 TESTING: {query[:80]}...")
        print("=" * 80)
        
        # Test 1: Normal search engine (what you used)
        print("\n1️⃣ NORMAL SEARCH ENGINE (like your test):")
        print("-" * 50)
        
        engine = SearchEngine(verbose=False)
        normal_results = engine.search(query, limit=5, search_type="precise_paragraph")
        
        print(f"Found {len(normal_results)} results:")
        paragraphs_found = set()
        for r in normal_results:
            paragraph = r.get("paragraph", "")
            if paragraph:
                paragraphs_found.add(paragraph)
                print(f"   • {paragraph}")
        
        print(f"📋 Normal search found: {sorted(paragraphs_found)}")
        
        # Test 2: RAG orchestrator (proper multi-part query handling)
        print("\n2️⃣ RAG ORCHESTRATOR (intelligent decomposition):")
        print("-" * 50)
        
        config = RAGConfig(verbose=False, enable_query_decomposition=True)
        orchestrator = RAGOrchestrator(engine, config)
        
        rag_response = orchestrator.process_query(query)
        
        print(f"Decomposition used: {rag_response.decomposition_used}")
        print(f"Found {len(rag_response.sources)} documents:")
        
        rag_paragraphs = set()
        for doc in rag_response.sources:
            paragraph = doc.get("paragraph", "")
            if paragraph:
                rag_paragraphs.add(paragraph)
                print(f"   • {paragraph}")
        
        print(f"📋 RAG found: {sorted(rag_paragraphs)}")
        
        # Analysis
        print(f"\n📊 ANALYSIS:")
        print("-" * 30)
        
        has_19b = any("19 B" in p for p in rag_paragraphs)
        has_19c = any("19 C" in p for p in rag_paragraphs)
        
        print(f"✅ Found § 19 B: {has_19b}")
        print(f"✅ Found § 19 C: {has_19c}")
        
        if has_19b and has_19c:
            print("🎯 SUCCESS: RAG found BOTH paragraphs for comparison!")
        else:
            print("⚠️ Missing one or both paragraphs")
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_abl_comparison() 