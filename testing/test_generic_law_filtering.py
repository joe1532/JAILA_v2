#!/usr/bin/env python3
"""Test generic law filtering with different laws"""

def test_generic_law_filtering():
    """Test that law filtering works for different laws, not just kildeskatteloven"""
    try:
        from core.search.search_orchestrator import SearchEngine
        from core.orchestrator import RAGOrchestrator, RAGConfig
        
        engine = SearchEngine(verbose=False)
        config = RAGConfig(verbose=True, enable_query_decomposition=True)
        orchestrator = RAGOrchestrator(engine, config)
        
        # Test queries for different laws
        test_queries = [
            "hvad er forskellen på ligningslovens § 9 A og ligningslovens § 16 A?",
            "sammenligning mellem aktieavancebeskatningslovens § 1 og aktieavancebeskatningslovens § 12"
        ]
        
        for query in test_queries:
            print(f"\n🧪 Testing: {query}")
            print("=" * 60)
            
            # Test law detection
            detected_law = orchestrator._detect_query_law(query)
            print(f"🎯 Detected law: {detected_law}")
            
            # Test short query (no full RAG to save time)
            try:
                response = orchestrator.process_query(query)
                
                # Check document distribution
                law_docs = {}
                for doc in response.sources:
                    title = doc.get("title", "Unknown").lower()
                    for law_key in ['kildeskatteloven', 'ligningsloven', 'aktieavancebeskatningsloven']:
                        if law_key in title:
                            law_docs[law_key] = law_docs.get(law_key, 0) + 1
                            break
                
                print(f"📊 Document distribution: {law_docs}")
                
                # Check if target law is prioritized
                target_law_key = detected_law.lower() if detected_law else None
                if target_law_key and target_law_key in law_docs:
                    target_count = law_docs[target_law_key]
                    total_count = sum(law_docs.values())
                    percentage = (target_count / total_count * 100) if total_count > 0 else 0
                    print(f"✅ Target law ({target_law_key}): {target_count}/{total_count} docs ({percentage:.1f}%)")
                else:
                    print(f"⚠️ Target law not found in results")
                    
            except Exception as e:
                print(f"❌ Query failed: {e}")
                
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_generic_law_filtering() 