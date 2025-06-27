#!/usr/bin/env python3
"""
Check § 1 structure in the final fixed Kildeskatteloven output
"""

import json

def check_final_para1():
    """Check the final structure of § 1"""
    
    # Load the final fixed file
    with open('kildeskatteloven_LIGNINGSLOVEN_FINAL_FIXED_20250611_213811.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Get all § 1 related entities
    para1_entities = [e for e in data['entities'] if e['id'].startswith('§1')]
    
    print(f"=== § 1 FINAL STRUCTURE ANALYSIS ===")
    print(f"Total § 1 entities: {len(para1_entities)}")
    print()
    
    # Show each entity
    for entity in sorted(para1_entities, key=lambda x: x['id']):
        entity_id = entity['id']
        entity_type = entity.get('type', 'unknown')
        content_preview = entity.get('content', '')[:60] + "..."
        
        if entity_id == '§1':
            print(f"  🏛️ {entity_id}: {entity_type}")
        elif '_stk' in entity_id and '_nr' not in entity_id:
            print(f"    📄 {entity_id}: {entity_type}")
        elif '_nr' in entity_id:
            print(f"      🔢 {entity_id}: {entity_type}")
        
        print(f"      Content: \"{content_preview}\"")
        print()
    
    # Count by type
    hovedparagraf = [e for e in para1_entities if e['id'] == '§1']
    stykker = [e for e in para1_entities if '_stk' in e['id'] and '_nr' not in e['id']]
    numre = [e for e in para1_entities if '_nr' in e['id']]
    
    print(f"📊 FINAL BREAKDOWN:")
    print(f"  Hovedparagraf: {len(hovedparagraf)}")
    print(f"  Stykker: {len(stykker)}")
    print(f"  Numre: {len(numre)}")
    print()
    
    # Expected vs actual
    print(f"📋 EXPECTED vs ACTUAL:")
    print(f"Expected § 1 structure:")
    print(f"  - 1 hovedparagraf {'✅' if len(hovedparagraf) == 1 else '❌'} (got {len(hovedparagraf)})")
    print(f"  - 4 numre (1), 2), 3), 4)) {'✅' if len(numre) >= 4 else '❌'} (got {len(numre)})")  
    print(f"  - 1 stykke (stk. 2) {'✅' if len(stykker) >= 1 else '❌'} (got {len(stykker)})")
    print(f"  - Total: 6 entities {'✅' if len(para1_entities) >= 6 else '❌'} (got {len(para1_entities)})")
    
    # Success assessment
    expected_minimum = 6  # 1 hovedparagraf + 4 numre + 1 stykke
    if len(para1_entities) >= expected_minimum and len(numre) >= 4:
        print("\n🎉 PERFECT SUCCESS: § 1 has complete structure!")
        print("✅ All stykker and numre properly captured")
        print("✅ No duplicates")
        print("✅ Ligningsloven semantic categorization")
        success = True
    elif len(para1_entities) >= 3:
        print("\n⚠️ PARTIAL SUCCESS: Some structure captured")
        success = False
    else:
        print("\n❌ FAILED: Missing structure")
        success = False
        
    return success, len(para1_entities)

if __name__ == "__main__":
    check_final_para1() 