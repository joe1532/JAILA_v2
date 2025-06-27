#!/usr/bin/env python3
import weaviate

client = weaviate.Client("http://37.27.205.43:8080")

print("🔍 QUICK § 33 A CHECK...")

# Find § 33 A dokumenter
result = client.query.get('LegalDocument', ['title', 'paragraph', 'text']).with_where({
    'path': ['text'],
    'operator': 'Like', 
    'valueText': '*§ 33 A*'
}).with_limit(10).do()

docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
print(f"Found {len(docs)} documents with '§ 33 A'")

if docs:
    doc = docs[0]
    print(f"\nFirst document:")
    print(f"Title: {doc.get('title', 'N/A')}")
    print(f"Paragraph: {doc.get('paragraph', 'N/A')}")
    print(f"Text preview: {doc.get('text', '')[:200]}...")
    
    # Check actual paragraph field values
    paragraphs = [d.get('paragraph', '') for d in docs[:5]]
    unique_paragraphs = list(set(paragraphs))
    print(f"\nParagraph field values found: {unique_paragraphs}")

print("\nDone!") 