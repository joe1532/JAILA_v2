#!/usr/bin/env python3
"""
Test semantic search functionality
"""

import sys
import os

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

def test_semantic_search():
    """Test semantic search"""
    try:
        print("Testing Semantic Search")
        print("=" * 40)
        
        from core.search import SearchEngine
        engine = SearchEngine(verbose=True)
        
        if not engine.test_connection():
            print("Weaviate connection failed")
            return
        
        # Test semantic search directly
        test_queries = [
            "hvad er skattepligt",  # Conceptual question
            "hvordan beregnes skat",  # Process question
            "forskel mellem aktieindkomst og kapitalindkomst"  # Comparison question
        ]
        
        for query in test_queries:
            print(f"\nTesting semantic for: '{query}'")
            try:
                # Test direct semantic search
                results = engine.search(query, limit=3, search_type="semantic")
                print(f"   Found {len(results)} semantic results")
                
                for i, result in enumerate(results):
                    title = result.get('title', 'N/A')
                    search_method = result.get('search_method', 'N/A')
                    paragraph = result.get('paragraph', 'N/A')
                    text_preview = result.get('text', '')[:100] + "..." if result.get('text') else 'N/A'
                    print(f"   Result {i+1}: {title} - {paragraph} (method: {search_method})")
                    print(f"      Text: {text_preview}")
                    
            except Exception as e:
                print(f"   Error: {e}")
        
        print("\nSemantic search test complete")
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_semantic_search() 