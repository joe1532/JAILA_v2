#!/usr/bin/env python3
import weaviate

# Connect to Hetzner
client = weaviate.Client("http://37.27.205.43:8080")

print("🔍 COMPARING SEARCH METHODS: § 8 (known working) vs § 33A")

def test_paragraph(paragraph_text, name):
    print(f"\n=== TESTING {name} ===")
    
    # 1. WHERE search
    try:
        result = client.query.get('LegalDocument', ['title', 'paragraph']).with_where({
            'path': ['text'],
            'operator': 'Like', 
            'valueText': f'*{paragraph_text}*'
        }).with_limit(3).do()
        
        docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        print(f"WHERE search: {len(docs)} results")
    except Exception as e:
        print(f"WHERE search failed: {e}")
    
    # 2. Hybrid search
    try:
        result = client.query.get('LegalDocument', ['title', 'paragraph']).with_hybrid(paragraph_text).with_limit(3).do()
        
        docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        print(f"Hybrid search: {len(docs)} results")
        
        if docs and len(docs) > 0:
            for i, doc in enumerate(docs[:2]):
                print(f"  [{i+1}] {doc.get('title', 'N/A')[:30]} - {doc.get('paragraph', 'N/A')}")
                
    except Exception as e:
        print(f"Hybrid search failed: {e}")
    
    # 3. Semantic search
    try:
        result = client.query.get('LegalDocument', ['title', 'paragraph']).with_near_text({
            'concepts': [paragraph_text]
        }).with_limit(3).do()
        
        docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        print(f"Semantic search: {len(docs)} results")
    except Exception as e:
        print(f"Semantic search failed: {e}")
    
    # 4. BM25 search
    try:
        result = client.query.get('LegalDocument', ['title', 'paragraph']).with_bm25(paragraph_text).with_limit(3).do()
        
        docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        print(f"BM25 search: {len(docs)} results")
    except Exception as e:
        print(f"BM25 search failed: {e}")

# Test both paragraphs
test_paragraph("§ 8", "§ 8 (KNOWN WORKING)")
test_paragraph("§ 33A", "§ 33A (PROBLEM)")
test_paragraph("§ 33 A", "§ 33 A (ALTERNATIVE)")
test_paragraph("ligningslovens § 33A", "LIGNINGSLOVENS § 33A")

print("\n🔍 TESTING UDLANDSLEMPELSE KEYWORD:")
test_paragraph("udlandslempelse", "UDLANDSLEMPELSE")

print("\nDone!") 