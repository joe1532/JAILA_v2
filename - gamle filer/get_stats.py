import json

# Load the fixed data
with open('ligningsloven_granular_entities_fixed.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# Count by type
paragraphs = [e for e in data if e['metadata']['entity_type'] == 'paragraph']
stykker = [e for e in data if e['metadata']['entity_type'] == 'stykke']
numre = [e for e in data if e['metadata']['entity_type'] == 'nummer']

print("📊 FORBEDREDE RESULTATER:")
print(f"   📋 Paragraffer (§): {len(paragraphs)}")
print(f"   📝 Stykker (stk.): {len(stykker)}")
print(f"   🔢 Numre (nr.): {len(numre)}")
print(f"   📦 Total enheder: {len(data)}")

# Show some key paragraphs
key_paragraphs = ['§15O', '§15P', '§15Q', '§15R', '§16A', '§16B', '§16C']
found_key = [p['id'] for p in paragraphs if p['id'] in key_paragraphs]

print(f"\n🔍 VIGTIGE PARAGRAFFER FUNDET:")
print(f"   {', '.join(found_key)}")

print(f"\n📋 ALLE PARAGRAFFER:")
paragraph_ids = [p['id'] for p in paragraphs]
print(f"   {', '.join(paragraph_ids[:20])}...")  # First 20
print(f"   ...og {len(paragraph_ids)-20} flere") 