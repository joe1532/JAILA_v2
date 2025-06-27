#!/usr/bin/env python3
"""
Check § 1 structure in the complete Kildeskatteloven output
"""

import json

def check_para1_structure():
    """Check the structure of § 1"""
    
    # Load the complete structure file
    with open('kildeskatteloven_LIGNINGSLOVEN_COMPLETE_20250611_213037.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Get all § 1 related entities
    para1_entities = [e for e in data['entities'] if e['id'].startswith('§1')]
    
    print(f"=== § 1 STRUCTURE ANALYSIS ===")
    print(f"Total § 1 entities: {len(para1_entities)}")
    print()
    
    # Categorize entities
    hovedparagraf = []
    stykker = []
    numre = []
    
    for entity in para1_entities:
        entity_id = entity['id']
        entity_type = entity.get('type', 'unknown')
        
        if entity_id == '§1':
            hovedparagraf.append(entity)
        elif '_stk' in entity_id and '_nr' not in entity_id:
            stykker.append(entity)
        elif '_nr' in entity_id:
            numre.append(entity)
    
    print(f"📋 BREAKDOWN:")
    print(f"  Hovedparagraf: {len(hovedparagraf)}")
    print(f"  Stykker: {len(stykker)}")
    print(f"  Numre: {len(numre)}")
    print()
    
    print(f"📄 DETAILED STRUCTURE:")
    
    # Show hovedparagraf
    if hovedparagraf:
        for entity in hovedparagraf:
            print(f"  {entity['id']}: {entity['type']} - \"{entity['content'][:60]}...\"")
    
    # Show stykker
    if stykker:
        print(f"\n  Stykker:")
        for entity in sorted(stykker, key=lambda x: x['id']):
            print(f"    {entity['id']}: {entity['type']} - \"{entity['content'][:50]}...\"")
    
    # Show numre  
    if numre:
        print(f"\n  Numre:")
        for entity in sorted(numre, key=lambda x: x['id']):
            print(f"    {entity['id']}: {entity['type']} - \"{entity['content'][:40]}...\"")
    
    print()
    
    # Expected vs actual
    print(f"📊 EXPECTED vs ACTUAL:")
    print(f"From earlier analysis, § 1 should have:")
    print(f"  - 1 hovedparagraf ✓ (got {len(hovedparagraf)})")
    print(f"  - 1 stykke (stk. 2) ✓ (got {len(stykker)})")  
    print(f"  - 4 numre (1, 2, 3, 4) {'✓' if len(numre) >= 4 else '❌'} (got {len(numre)})")
    print(f"  - Total: 6 entities {'✓' if len(para1_entities) >= 6 else '❌'} (got {len(para1_entities)})")
    
    # Check if we have proper parsing
    if len(para1_entities) >= 6 and len(numre) >= 4:
        print("\n✅ SUCCESS: § 1 now has complete structure with stykker and numre!")
    elif len(para1_entities) > 1:
        print("\n⚠️ PARTIAL: Some structure captured, but may need refinement")
    else:
        print("\n❌ ISSUE: Still missing sub-structure")
        
    return len(para1_entities)

if __name__ == "__main__":
    check_para1_structure() 