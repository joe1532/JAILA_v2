#!/usr/bin/env python3
"""Simple test for query decomposition"""

def test_simple():
    try:
        from core.search.search_orchestrator import SearchEngine
        from core.orchestrator import RAGOrchestrator, RAGConfig
        
        engine = SearchEngine(verbose=False)
        config = RAGConfig(verbose=True, enable_query_decomposition=True)
        orchestrator = RAGOrchestrator(engine, config)
        
        query = "hvad er forskellen på ligningslovens § 1, stk. 1, nr. 1 og ligningslovens § 7, stk. 1?"
        print(f"Testing: {query}")
        
        response = orchestrator.process_query(query)
        
        print(f"\nRESULTS:")
        print(f"Decomposition Used: {response.decomposition_used}")
        print(f"Strategy: {response.metadata.get('decomposition_plan', {}).get('strategy', 'unknown')}")
        print(f"Subqueries: {len(response.metadata.get('decomposition_plan', {}).get('subqueries', []))}")
        
        decomp_plan = response.metadata.get('decomposition_plan', {})
        if decomp_plan.get('needs_decomposition'):
            print(f"\nSUBQUERIES:")
            for i, subq in enumerate(decomp_plan.get('subqueries', []), 1):
                print(f"   {i}. {subq}")
        
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    test_simple() 