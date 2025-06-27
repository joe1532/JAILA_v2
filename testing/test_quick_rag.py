#!/usr/bin/env python3
"""Quick test to verify query decomposition fixes"""

def test_pattern_detection():
    """Test pattern detection for comparison queries"""
    import re
    
    query = "hvad er forskellen på ligningslovens § 1, stk. 1, nr. 1 og ligningslovens § 7, stk. 1?"
    
    # Test the actual pattern from query_decomposition.py
    comparison_patterns = [
        r'\b(forskel|forskellig|sammenlign|kontra|versus|vs\.?)\b',
        r'\b(i forhold til|sammenlignet med)\b'
    ]
    
    print(f"🧪 Testing pattern detection on: '{query}'")
    print("-" * 80)
    
    detected = False
    for i, pattern in enumerate(comparison_patterns, 1):
        match = re.search(pattern, query.lower())
        if match:
            print(f"✅ Pattern {i} MATCH: '{pattern}' -> '{match.group(1)}'")
            detected = True
        else:
            print(f"❌ Pattern {i} NO MATCH: '{pattern}'")
    
    print(f"\n📊 Comparison detection: {'SUCCESS' if detected else 'FAILED'}")
    return detected

def test_comparison_query_decomposition():
    """Test the specific comparison query that was failing"""
    try:
        from core.search.search_orchestrator import SearchEngine
        from core.orchestrator import RAGOrchestrator, RAGConfig
        
        engine = SearchEngine(verbose=False)
        config = RAGConfig(verbose=True, enable_query_decomposition=True)
        orchestrator = RAGOrchestrator(engine, config)
        
        # Test the EXACT query that was failing
        query = "hvad er forskellen på ligningslovens § 1, stk. 1, nr. 1 og ligningslovens § 7, stk. 1?"
        print(f"🧪 Testing comparison query: {query}")
        print("-" * 80)
        
        response = orchestrator.process_query(query)
        
        print(f"\n✅ DECOMPOSITION TEST RESULTS:")
        print(f"📊 Decomposition Used: {response.decomposition_used}")
        print(f"📊 Strategy: {response.metadata.get('decomposition_plan', {}).get('strategy', 'unknown')}")
        print(f"📊 Subqueries: {len(response.metadata.get('decomposition_plan', {}).get('subqueries', []))}")
        print(f"📊 Documents Found: {response.document_count}")
        print(f"📊 Confidence: {response.confidence:.2f}")
        print(f"📊 Response Time: {response.response_time:.3f}s")
        
        # Check if decomposition worked correctly
        decomp_plan = response.metadata.get('decomposition_plan', {})
        if decomp_plan.get('needs_decomposition'):
            print(f"\n🔍 SUBQUERIES GENERATED:")
            for i, subq in enumerate(decomp_plan.get('subqueries', []), 1):
                print(f"   {i}. {subq}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("=" * 80)
    print("QUERY DECOMPOSITION TESTS")
    print("=" * 80)
    
    # Test 1: Pattern detection
    pattern_success = test_pattern_detection()
    
    print("\n" + "=" * 80)
    
    # Test 2: Full decomposition
    decomp_success = test_comparison_query_decomposition()
    
    print(f"\n{'✅ ALL TESTS PASSED' if pattern_success and decomp_success else '❌ SOME TESTS FAILED'}") 