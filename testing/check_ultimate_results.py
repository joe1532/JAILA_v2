import json

# Load the ultimate results
with open('kildeskatteloven_ULTIMATE_100_PERCENT_20250611_121423.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print("🎯 ULTIMATE RESULTS:")
print(f"   📄 Total entities: {data['statistics']['total_entities']}")
print(f"   📝 Provision entities: {data['statistics']['provision_entities']}")
print(f"   🔢 Numre entities: {data['statistics']['numre_entities']}")
print(f"   📋 § 1 numre: {data['statistics']['section_1_numre']}/4 {'✅' if data['statistics']['complete_section_1'] else '❌'}")
print(f"   📋 § 1 list: {data['statistics']['section_1_numre_list']}")
print(f"   📋 § 2 numre: {data['statistics']['section_2_numre']}/29 {'✅' if data['statistics']['complete_section_2'] else '❌'}")
print(f"   📋 § 2 list: {data['statistics']['section_2_numre_list']}")
print(f"   🔗 Relations: {data['statistics']['total_relations']}")
print(f"   📈 Coverage: {data['statistics']['coverage_percentage']}")
print(f"   🏆 Quality: {data['statistics']['quality_score']}")

# Check if 100% complete
if data['statistics']['complete_section_1'] and data['statistics']['complete_section_2']:
    print(f"\n🏆 MISSION ACCOMPLISHED!")
    print(f"🎉 100% COMPLETE KILDESKATTELOVEN KNOWLEDGE GRAPH!")
else:
    print(f"\n⚠️  Not quite 100% yet...")
    
    # Show what's missing in § 1
    if not data['statistics']['complete_section_1']:
        all_section_1 = set(range(1, 5))
        found_section_1 = set(data['statistics']['section_1_numre_list'])
        missing_section_1 = all_section_1 - found_section_1
        print(f"   Missing in § 1: {sorted(missing_section_1)}")
    
    # Show what's missing in § 2
    if not data['statistics']['complete_section_2']:
        all_section_2 = set(range(1, 30))
        found_section_2 = set(data['statistics']['section_2_numre_list'])
        missing_section_2 = all_section_2 - found_section_2
        print(f"   Missing in § 2: {sorted(missing_section_2)}") 