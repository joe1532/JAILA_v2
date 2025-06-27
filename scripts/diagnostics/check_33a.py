#!/usr/bin/env python3
import json
import weaviate

print("🔍 § 33 A CONTENT CHECK")
print("=" * 50)

# Check source file
print("Checking source file...")
try:
    with open('embeding-import/input/Ligningsloven (2025-04-11 nr. 42)_chunks.jsonl', 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    chunks = [json.loads(line) for line in lines if line.strip()]
    para_33a = [chunk for chunk in chunks if chunk.get('paragraph') == '§ 33 A']
    
    print(f"✅ Found {len(para_33a)} § 33 A chunks in source file")
    for chunk in para_33a:
        stk = chunk.get('stk', 'N/A')
        text = chunk.get('text', '')[:50]
        print(f"   - stk. {stk}: {text}...")

except Exception as e:
    print(f"❌ Source file error: {e}")

# Check database
print("\nChecking database...")
try:
    client = weaviate.Client("http://localhost:8080")
    
    result = client.query.get("LegalDocument", ["chunk_id", "paragraph", "stk", "text"]) \
        .where({"path": ["paragraph"], "operator": "Equal", "valueString": "§ 33 A"}) \
        .do()
    
    docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
    print(f"✅ Found {len(docs)} § 33 A chunks in database")
    for doc in docs:
        stk = doc.get('stk', 'N/A')
        text = doc.get('text', '')[:50]
        print(f"   - stk. {stk}: {text}...")

except Exception as e:
    print(f"❌ Database error: {e}")

print("\n📊 CONCLUSION:")
if len(para_33a) > 0 and len(docs) == 0:
    print("❌ § 33 A exists in source but NOT in database - UPLOAD NEEDED!")
else:
    print("✅ Check complete") 