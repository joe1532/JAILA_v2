#!/usr/bin/env python3
"""
Basic search test script
"""

import sys
import os

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

def test_search():
    """Test basic search functionality"""
    try:
        print("🔍 Testing JAILA RAG Search Engine")
        print("=" * 40)
        
        # Import search engine
        from core.search import SearchEngine
        print("✅ Import successful")
        
        # Initialize engine
        engine = SearchEngine(verbose=True)
        print("✅ Engine initialized")
        
        # Test connection
        if engine.test_connection():
            print("✅ Weaviate connection OK")
        else:
            print("❌ Weaviate connection failed")
            return
        
        # Test searches
        test_queries = [
            "§ 2",
            "ligningslovens § 9 A", 
            "kildeskattelovens § 1, stk. 1, nr. 1",
            "skattepligt"
        ]
        
        for query in test_queries:
            print(f"\n🔎 Testing: '{query}'")
            try:
                results = engine.search(query, limit=2)
                print(f"   Found {len(results)} results")
                
                for i, result in enumerate(results):
                    title = result.get('title', 'N/A')
                    paragraph = result.get('paragraph', 'N/A')
                    text_preview = result.get('text', '')[:100] + "..." if result.get('text') else 'N/A'
                    print(f"   Result {i+1}: {title} - {paragraph}")
                    print(f"   Text: {text_preview}")
                    
            except Exception as e:
                print(f"   ❌ Error: {e}")
        
        print("\n✅ Basic search test complete")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_search() 