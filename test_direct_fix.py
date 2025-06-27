#!/usr/bin/env python3
import weaviate

client = weaviate.Client("http://37.27.205.43:8080")

print("🔧 TESTING DIRECT FIX FOR § 33 A SEARCH...")

# Test 1: Find § 33 A documents and get actual data
result = client.query.get('LegalDocument', ['title', 'paragraph', 'text', 'chunk_id']).with_where({
    'path': ['text'],
    'operator': 'Like', 
    'valueText': '*§ 33 A*'
}).with_limit(3).do()

docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
print(f"Found {len(docs)} documents with '§ 33 A' in TEXT field")

for i, doc in enumerate(docs):
    print(f"\n[{i+1}] Title: {doc.get('title', 'N/A')}")
    print(f"    Paragraph field: '{doc.get('paragraph', 'N/A')}'")
    print(f"    Chunk ID: {doc.get('chunk_id', 'N/A')[:8]}...")
    
    text = doc.get('text', '')
    # Find where § 33 A appears in the text
    if '§ 33 A' in text:
        start = text.find('§ 33 A')
        context = text[max(0, start-50):start+150]
        print(f"    Context: ...{context}...")

# Test 2: Check if there are any documents with paragraph='§ 33 A'
result2 = client.query.get('LegalDocument', ['title', 'paragraph', 'text']).with_where({
    'path': ['paragraph'],
    'operator': 'Equal',
    'valueString': '§ 33 A'
}).with_limit(5).do()

docs2 = result2.get('data', {}).get('Get', {}).get('LegalDocument', [])
print(f"\nDocuments with paragraph='§ 33 A': {len(docs2)}")

# Test 3: Check what paragraph values are available
result3 = client.query.get('LegalDocument', ['paragraph']).with_where({
    'path': ['paragraph'],
    'operator': 'Like',
    'valueText': '*33*'
}).with_limit(10).do()

docs3 = result3.get('data', {}).get('Get', {}).get('LegalDocument', [])
paragraphs = [d.get('paragraph', '') for d in docs3]
unique_paragraphs = list(set(paragraphs))
print(f"\nParagraph fields containing '33': {unique_paragraphs}")

print("\nDone!") 