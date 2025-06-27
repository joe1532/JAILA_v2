#!/usr/bin/env python3
"""
Test BM25 keyword search functionality
"""

import sys
import os

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

def test_bm25_search():
    """Test BM25 keyword search"""
    try:
        print("Testing BM25 Keyword Search")
        print("=" * 40)
        
        from core.search import SearchEngine
        engine = SearchEngine(verbose=True)
        
        if not engine.test_connection():
            print("Weaviate connection failed")
            return
        
        # Test BM25 search directly
        test_queries = [
            "skattepligt",
            "maskeret udbytte",
            "udbytteskat"
        ]
        
        for query in test_queries:
            print(f"\nTesting BM25 for: '{query}'")
            try:
                # Test direct keyword search
                results = engine.search(query, limit=3, search_type="keyword")
                print(f"   Found {len(results)} BM25 results")
                
                for i, result in enumerate(results):
                    title = result.get('title', 'N/A')
                    search_method = result.get('search_method', 'N/A')
                    text_preview = result.get('text', '')[:100] + "..." if result.get('text') else 'N/A'
                    print(f"   Result {i+1}: {title} (method: {search_method})")
                    print(f"      Text: {text_preview}")
                    
            except Exception as e:
                print(f"   Error: {e}")
        
        print("\nBM25 search test complete")
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_bm25_search() 