#!/usr/bin/env python3
"""Debug search for aktieavancebeskatningslovens § 19 C"""

from core.search.search_orchestrator import SearchEngine

def debug_abl_paragraphs():
    engine = SearchEngine(verbose=False)
    
    # Test searches for § 19 C
    test_queries = [
        "aktieavancebeskatningslovens § 19 C",
        "§ 19 C",
        "aktieavancebeskatningsloven § 19 C",
        "ABL § 19 C"
    ]
    
    print("🔍 SEARCHING FOR § 19 C IN AKTIEAVANCEBESKATNINGSLOVEN")
    print("=" * 60)
    
    for query in test_queries:
        print(f"\n📊 QUERY: '{query}'")
        print("-" * 40)
        
        results = engine.search(query, limit=5, search_type="precise_paragraph")
        print(f"Found {len(results)} results:")
        
        for i, r in enumerate(results, 1):
            title = r.get("title", "No title")
            paragraph = r.get("paragraph", "")
            text = r.get("text", "")[:100]
            
            print(f"{i}. {title} {paragraph}")
            print(f"   Text: {text}...")
            print()
    
    # Also search for all § 19 paragraphs to see what exists
    print("\n" + "=" * 60)
    print("🔍 ALL § 19 PARAGRAPHS IN AKTIEAVANCEBESKATNINGSLOVEN")
    print("=" * 60)
    
    results = engine.search("aktieavancebeskatningsloven § 19", limit=10, search_type="precise_paragraph")
    print(f"Found {len(results)} total § 19 results:")
    
    paragraphs_found = set()
    for r in results:
        paragraph = r.get("paragraph", "")
        if paragraph and "19" in paragraph:
            paragraphs_found.add(paragraph)
    
    print(f"📋 Available § 19 paragraphs: {sorted(paragraphs_found)}")

if __name__ == "__main__":
    debug_abl_paragraphs() 