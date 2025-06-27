#!/usr/bin/env python3
import weaviate

client = weaviate.Client("http://37.27.205.43:8080")

print("🎯 GETTING REAL § 33 A DOCUMENTS...")

# Get documents where paragraph field = '§ 33 A'
result = client.query.get('LegalDocument', ['title', 'paragraph', 'text', 'chunk_id']).with_where({
    'path': ['paragraph'],
    'operator': 'Equal',
    'valueString': '§ 33 A'
}).with_limit(5).do()

docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
print(f"Found {len(docs)} documents with paragraph='§ 33 A'")

for i, doc in enumerate(docs):
    print(f"\n[{i+1}] Title: {doc.get('title', 'N/A')}")
    print(f"    Paragraph: '{doc.get('paragraph', 'N/A')}'")
    print(f"    Chunk ID: {doc.get('chunk_id', 'N/A')}")
    
    text = doc.get('text', '')[:300]
    print(f"    Text: {text}...")

# Test hybrid search on these correct documents
print(f"\n🔍 TESTING HYBRID SEARCH WITH CORRECT § 33 A:")

try:
    result = client.query.get('LegalDocument', ['title', 'paragraph']).with_hybrid('§ 33 A', alpha=0.5).with_limit(5).do()
    
    if result and 'data' in result:
        docs = result['data']['Get']['LegalDocument']
        print(f"Hybrid search found: {len(docs)} documents")
        
        for i, doc in enumerate(docs[:3]):
            print(f"  [{i+1}] {doc.get('title', 'N/A')[:30]} - {doc.get('paragraph', 'N/A')}")
    else:
        print("Hybrid search returned no data")
        
except Exception as e:
    print(f"Hybrid search failed: {e}")

print("\nDone!") 