import json

with open('kildeskatteloven_FIXED_NUMRE_20250611_134545.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# Find all § 1 entities
para1_entities = [e for e in data['entities'] if e['paragraph'] == 1]

print(f"=== § 1 STRUKTUR ({len(para1_entities)} entities) ===")
for e in para1_entities:
    print(f"ID: {e['id']}")
    print(f"  Type: {e['type']}")
    print(f"  Title: {e['title']}")
    print(f"  Stykke: {e['stykke']}")
    print(f"  Nummer: {e['nummer']}")
    print()

print("=== RETRIEVAL PROBLEM ===")
print("Nuværende struktur:")
for e in para1_entities:
    if e['type'] == 'nummer':
        print(f"  {e['id']} -> {e['title']}")

print("\nMen brugere vil søge på:")
print("  '§ 1, stk. 1, nr. 1' (formel reference)")
print("  '§ 1, nr. 1' (kort reference)")
print("  'kildeskattelovens § 1, nr. 1'")
print("  'KSL § 1, stk. 1, nr. 1'")

print("\n=== LØSNINGSFORSLAG ===")
print("1. Tilføj alias-felter til hver entity")
print("2. Lav fuzzy matching i retriever")
print("3. Normaliser references før søgning") 