#!/usr/bin/env python3
import weaviate

client = weaviate.Client("http://37.27.205.43:8080")

print("🔍 SEARCHING FOR LIGNINGSLOVENS § 33 A...")

# Search for Ligningsloven documents containing 33
result = client.query.get('LegalDocument', ['title', 'paragraph', 'text']).with_where({
    'operator': 'And',
    'operands': [
        {
            'path': ['title'],
            'operator': 'Like',
            'valueText': '*Ligningsloven*'
        },
        {
            'path': ['text'],
            'operator': 'Like',
            'valueText': '*33*'
        }
    ]
}).with_limit(10).do()

docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
print(f"Ligningsloven documents containing '33': {len(docs)}")

for i, doc in enumerate(docs):
    title = doc.get('title', 'N/A')
    paragraph = doc.get('paragraph', 'N/A') 
    text = doc.get('text', '')
    print(f"\n[{i+1}] {title} - {paragraph}")
    
    # Look for specific § 33 references
    if '§ 33' in text:
        start = text.find('§ 33')
        context = text[max(0, start-30):start+100]
        print(f"    Context: ...{context}...")

# Search specifically for udlandslempelse
print(f"\n🔍 SEARCHING FOR 'udlandslempelse' in Ligningsloven...")

result2 = client.query.get('LegalDocument', ['title', 'paragraph', 'text']).with_where({
    'operator': 'And',
    'operands': [
        {
            'path': ['title'],
            'operator': 'Like',
            'valueText': '*Ligningsloven*'
        },
        {
            'path': ['text'],
            'operator': 'Like',
            'valueText': '*udlandslempelse*'
        }
    ]
}).with_limit(5).do()

docs2 = result2.get('data', {}).get('Get', {}).get('LegalDocument', [])
print(f"Ligningsloven documents with 'udlandslempelse': {len(docs2)}")

for i, doc in enumerate(docs2):
    paragraph = doc.get('paragraph', 'N/A')
    print(f"  [{i+1}] Paragraph: {paragraph}")

print("\nDone!") 