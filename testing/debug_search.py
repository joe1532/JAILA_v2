#!/usr/bin/env python3
"""
Debug script to check database content for paragraph searches
"""

import sys
import os

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

def debug_search():
    """Debug search functionality"""
    try:
        print("🔍 DEBUGGING SEARCH FUNCTIONALITY")
        print("=" * 50)
        
        from core.search import SearchEngine
        engine = SearchEngine(verbose=False)
        
        if not engine.test_connection():
            print("❌ Weaviate connection failed")
            return
        
        # Get some sample paragraphs to see the data structure
        print("\n📊 SAMPLE PARAGRAPHS IN DATABASE:")
        print("-" * 30)
        
        # Get first few paragraphs
        results = (
            engine.weaviate_client.client.query
            .get("LegalDocument", [
                "chunk_id", "title", "paragraph", "stk", "nr", "type", "text"
            ])
            .with_where({
                "path": ["type"],
                "operator": "Equal",
                "valueText": "paragraf"
            })
            .with_limit(5)
            .do()
        )
        
        documents = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
        
        for i, doc in enumerate(documents):
            print(f"\nSample {i+1}:")
            print(f"  Title: {doc.get('title', 'N/A')}")
            print(f"  Paragraph: '{doc.get('paragraph', 'N/A')}'")
            print(f"  Stk: '{doc.get('stk', 'N/A')}'")
            print(f"  Nr: '{doc.get('nr', 'N/A')}'")
            print(f"  Type: '{doc.get('type', 'N/A')}'")
            print(f"  Text preview: {doc.get('text', '')[:100]}...")
        
        # Test specific searches
        print("\n🎯 TESTING SPECIFIC WHERE CLAUSES:")
        print("-" * 40)
        
        # Test 1: Look for § 1 in Kildeskatteloven
        print("\n1. Looking for § 1 in Kildeskatteloven:")
        test_where = {
            "operator": "And",
            "operands": [
                {
                    "path": ["paragraph"],
                    "operator": "Equal",
                    "valueText": "§ 1"
                },
                {
                    "path": ["title"],
                    "operator": "Equal",
                    "valueText": "Kildeskatteloven"
                },
                {
                    "path": ["type"],
                    "operator": "Equal",
                    "valueText": "paragraf"
                }
            ]
        }
        
        results = (
            engine.weaviate_client.client.query
            .get("LegalDocument", [
                "chunk_id", "title", "paragraph", "stk", "nr", "type"
            ])
            .with_where(test_where)
            .with_limit(5)
            .do()
        )
        
        documents = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
        print(f"   Found {len(documents)} results")
        
        for doc in documents:
            print(f"   - {doc.get('title')} {doc.get('paragraph')} stk.{doc.get('stk', 'N/A')} nr.{doc.get('nr', 'N/A')}")
        
        # Test 2: Look for any § 1 paragraphs
        print("\n2. Looking for any § 1 paragraphs:")
        test_where2 = {
            "operator": "And",
            "operands": [
                {
                    "path": ["paragraph"],
                    "operator": "Equal",
                    "valueText": "§ 1"
                },
                {
                    "path": ["type"],
                    "operator": "Equal",
                    "valueText": "paragraf"
                }
            ]
        }
        
        results = (
            engine.weaviate_client.client.query
            .get("LegalDocument", [
                "chunk_id", "title", "paragraph", "stk", "nr", "type"
            ])
            .with_where(test_where2)
            .with_limit(10)
            .do()
        )
        
        documents = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
        print(f"   Found {len(documents)} results")
        
        for doc in documents:
            print(f"   - {doc.get('title')} {doc.get('paragraph')} stk.{doc.get('stk', 'N/A')} nr.{doc.get('nr', 'N/A')}")
        
        # Test 3: Look for paragraphs with stk. 1
        print("\n3. Looking for paragraphs with stk. 1:")
        test_where3 = {
            "operator": "And",
            "operands": [
                {
                    "path": ["stk"],
                    "operator": "Equal",
                    "valueText": "1"
                },
                {
                    "path": ["type"],
                    "operator": "Equal",
                    "valueText": "paragraf"
                }
            ]
        }
        
        results = (
            engine.weaviate_client.client.query
            .get("LegalDocument", [
                "chunk_id", "title", "paragraph", "stk", "nr", "type"
            ])
            .with_where(test_where3)
            .with_limit(5)
            .do()
        )
        
        documents = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
        print(f"   Found {len(documents)} results")
        
        for doc in documents:
            print(f"   - {doc.get('title')} {doc.get('paragraph')} stk.{doc.get('stk', 'N/A')} nr.{doc.get('nr', 'N/A')}")
        
        print("\n✅ Debug complete")
        
    except Exception as e:
        print(f"❌ Debug failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_search() 