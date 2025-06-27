#!/usr/bin/env python3
"""
Quick test: Check if § 33A exists in database
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.search.search_orchestrator import SearchOrchestrator
import weaviate

def test_33a():
    print("🔍 Testing § 33A existence...")
    
    try:
        # Initialize search
        search = SearchOrchestrator()
        
        # Test different § 33A queries
        queries = [
            "§ 33A",
            "ligningslovens § 33A", 
            "§ 33 A",
            "33A",
            "udlandslempelse"
        ]
        
        for query in queries:
            print(f"\n🔍 Query: '{query}'")
            results = search.search(query, limit=3)
            print(f"   Results: {len(results)}")
            
            if results:
                for i, result in enumerate(results[:2], 1):
                    title = result.get('title', 'No title')[:60]
                    text = result.get('text', 'No text')[:100]
                    print(f"   {i}. {title}...")
                    print(f"      {text}...")
                    
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

def check_33a_in_db():
    print("🔍 QUICK § 33A DATABASE CHECK")
    print("=" * 50)
    
    client = weaviate.Client("http://localhost:8080")
    
    # Search for § 33A variants
    searches = [
        "§ 33A",
        "§ 33 A", 
        "paragraf 33A",
        "33A",
        "33 A"
    ]
    
    total_found = 0
    
    for search_term in searches:
        try:
            result = (client.query
                     .get("LegalDocument", ["title", "content", "chunk_id"])
                     .with_where({
                         "path": ["content"],
                         "operator": "Like", 
                         "valueText": f"*{search_term}*"
                     })
                     .with_limit(3)
                     .do())
            
            docs = result.get("data", {}).get("Get", {}).get("LegalDocument", [])
            count = len(docs)
            total_found += count
            
            print(f"🔍 '{search_term}': {count} resultater")
            
            if count > 0:
                for doc in docs[:1]:  # Show first result
                    content_preview = doc.get("content", "")[:100] + "..."
                    print(f"   📄 {content_preview}")
                    
        except Exception as e:
            print(f"❌ Fejl ved '{search_term}': {e}")
    
    print(f"\n📊 TOTAL RESULTATER: {total_found}")
    
    if total_found == 0:
        print("❌ § 33A findes IKKE i LegalDocument database!")
        print("🔧 LØSNING: Upload Ligningsloven med § 33A igen")
    else:
        print("✅ § 33A findes i databasen")

if __name__ == "__main__":
    test_33a()
    check_33a_in_db() 