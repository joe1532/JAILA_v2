import json
from collections import Counter

# Load the perfect results
with open('kildeskatteloven_PERFECT_100_PERCENT_20250611_122715.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print("🎯 PERFECT RESULTS ANALYSIS:")
print(f"   📄 Total entities: {data['statistics']['total_entities']}")
print(f"   📝 Provision entities: {data['statistics']['provision_entities']}")
print(f"   🔢 Numre entities: {data['statistics']['numre_entities']}")
print(f"   📋 § 1 numre: {data['statistics']['section_1_numre']}/4 {'✅' if data['statistics']['complete_section_1'] else '❌'}")
print(f"   📋 § 1 list: {data['statistics']['section_1_numre_list']}")
print(f"   📋 § 2 numre: {data['statistics']['section_2_numre']}/29 {'✅' if data['statistics']['complete_section_2'] else '❌'}")
print(f"   📋 § 2 list: {data['statistics']['section_2_numre_list']}")

# Analyze duplicates in § 2
section_2_numre = data['statistics']['section_2_numre_list']
counter = Counter(section_2_numre)
duplicates = {nr: count for nr, count in counter.items() if count > 1}

if duplicates:
    print(f"\n🔍 DUPLICATES FOUND IN § 2:")
    for nr, count in duplicates.items():
        print(f"   Nr. {nr}: {count} times")
else:
    print(f"\n✅ NO DUPLICATES - PERFECT!")

# Check for missing numre
missing_section_1 = set(range(1, 5)) - set(data['statistics']['section_1_numre_list'])
missing_section_2 = set(range(1, 30)) - set(data['statistics']['section_2_numre_list'])

print(f"\n📋 MISSING ANALYSIS:")
print(f"   § 1 missing: {sorted(missing_section_1) if missing_section_1 else 'None'}")
print(f"   § 2 missing: {sorted(missing_section_2) if missing_section_2 else 'None'}")

# Overall assessment
if data['statistics']['complete_section_1'] and not missing_section_2:
    print(f"\n🏆 MISSION STATUS: SUCCESS!")
    print(f"✅ § 1: Complete (4/4)")
    print(f"✅ § 2: All numbers present (29/29)")
    print(f"🎉 100% COMPLETE KILDESKATTELOVEN KNOWLEDGE GRAPH!")
    if duplicates:
        print(f"⚠️ Note: Some duplicates found, but all numbers are present")
else:
    print(f"\n⚠️ MISSION STATUS: Almost there...")
    if not data['statistics']['complete_section_1']:
        print(f"❌ § 1: {missing_section_1}")
    if missing_section_2:
        print(f"❌ § 2: {missing_section_2}")

print(f"\n📊 FINAL SCORE:")
print(f"   🔢 Total numre found: {len(section_2_numre) + len(data['statistics']['section_1_numre_list'])}")
print(f"   🎯 Target numre: 33 (4 + 29)")
print(f"   📈 Coverage: {data['statistics']['coverage_percentage']}")
print(f"   🏆 Quality: {data['statistics']['quality_score']}")

# Show a few sample entities
print(f"\n🔍 SAMPLE ENTITIES:")
entities = data['entities'][:5]
for entity in entities:
    if entity.get('metadata', {}).get('nr'):
        para = entity['metadata']['paragraph']
        nr = entity['metadata']['nr']
        title = entity['title']
        print(f"   § {para} nr. {nr}: {title}") 