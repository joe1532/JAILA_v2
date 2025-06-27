#!/usr/bin/env python3
"""
Debug WHERE clause generation
"""

import sys
import os

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

def debug_where_clause():
    """Debug WHERE clause generation"""
    try:
        print("🔍 DEBUGGING WHERE CLAUSE GENERATION")
        print("=" * 50)
        
        from core.search import SearchEngine
        engine = SearchEngine(verbose=False)
        
        if not engine.test_connection():
            print("❌ Weaviate connection failed")
            return
        
        # Test the exact query that's failing
        query = "kildeskattelovens § 1, stk. 1, nr. 1"
        
        # Get the search strategies
        strategies = engine.search_strategies
        
        # Detect components
        paragraph_refs = strategies.detect_paragraph_references(query)
        stykke_refs = strategies.detect_stykke_references(query)
        nummer_refs = strategies.detect_nummer_references(query)
        law_filter = strategies.detect_law_filter(query)
        
        print(f"Query: {query}")
        print(f"Paragraph refs: {paragraph_refs}")
        print(f"Stykke refs: {stykke_refs}")
        print(f"Nummer refs: {nummer_refs}")
        print(f"Law filter: {law_filter}")
        
        if paragraph_refs and stykke_refs and nummer_refs:
            paragraph_ref = paragraph_refs[0]
            stykke_ref = stykke_refs[0]
            nummer_ref = nummer_refs[0]
            
            # Build the WHERE clause
            where_clause = strategies._build_precise_where_clause_with_nummer(
                paragraph_ref, stykke_ref, nummer_ref, law_filter
            )
            
            print(f"\nGenerated WHERE clause:")
            import json
            print(json.dumps(where_clause, indent=2))
            
            # Test this WHERE clause
            print(f"\nTesting WHERE clause...")
            results = (
                engine.weaviate_client.client.query
                .get("LegalDocument", [
                    "chunk_id", "title", "paragraph", "stk", "nr", "type"
                ])
                .with_where(where_clause)
                .with_limit(5)
                .do()
            )
            
            documents = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
            print(f"Found {len(documents)} results")
            
            for doc in documents:
                print(f"   - {doc.get('title')} {doc.get('paragraph')} stk.{doc.get('stk', 'N/A')} nr.{doc.get('nr', 'N/A')}")
        
        # Also test what's actually in the database for this specific combination
        print(f"\n🔍 MANUAL SEARCH FOR EXACT MATCH:")
        print("-" * 30)
        
        manual_where = {
            "operator": "And",
            "operands": [
                {
                    "path": ["paragraph"],
                    "operator": "Equal",
                    "valueText": "§ 1"
                },
                {
                    "path": ["stk"],
                    "operator": "Equal",
                    "valueText": "1"
                },
                {
                    "path": ["nr"],
                    "operator": "Equal",
                    "valueText": "1"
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
        
        print("Manual WHERE clause:")
        print(json.dumps(manual_where, indent=2))
        
        results = (
            engine.weaviate_client.client.query
            .get("LegalDocument", [
                "chunk_id", "title", "paragraph", "stk", "nr", "type", "text"
            ])
            .with_where(manual_where)
            .with_limit(5)
            .do()
        )
        
        documents = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
        print(f"Manual search found {len(documents)} results")
        
        for doc in documents:
            print(f"   - {doc.get('title')} {doc.get('paragraph')} stk.{doc.get('stk', 'N/A')} nr.{doc.get('nr', 'N/A')}")
            print(f"     Text: {doc.get('text', '')[:100]}...")
        
        print("\n✅ Debug complete")
        
    except Exception as e:
        print(f"❌ Debug failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_where_clause() 