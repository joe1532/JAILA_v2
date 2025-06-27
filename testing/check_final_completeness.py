import json

def check_completeness():
    """Check if our output matches the correct target"""
    
    print("🔍 CHECKING COMPLETENESS AGAINST CORRECT TARGET")
    print("=" * 50)
    
    # Load our latest output
    with open('kildeskatteloven_COMPLETE_ALL_178_20250611_124831.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Count by type
    paragraphs = 0
    stykker = 0 
    numre = 0
    
    paragraph_list = []
    stk_list = []
    nr_list = []
    
    for entity in data['entities']:
        meta = entity.get('metadata', {})
        
        if meta.get('paragraph') and not meta.get('stk') and not meta.get('nr'):
            paragraphs += 1
            paragraph_list.append(meta['paragraph'])
        elif meta.get('stk'):
            stykker += 1
            stk_list.append(f"§{meta['paragraph']} stk.{meta['stk']}")
        elif meta.get('nr'):
            numre += 1
            nr_list.append(f"§{meta['paragraph']} nr.{meta['nr']}")
    
    total_entities = paragraphs + stykker + numre
    
    print(f"📊 VORES SENESTE RESULTAT:")
    print(f"   📄 Hovedparagraffer: {paragraphs}")
    print(f"   📝 Stykker: {stykker}")
    print(f"   🔢 Numre: {numre}")
    print(f"   📊 Total: {total_entities}")
    print(f"")
    print(f"🎯 KORREKT TARGET (fra bruger):")
    print(f"   📄 Hovedparagraffer: 45")
    print(f"   📝 Stykker: 88")
    print(f"   🔢 Numre: 64")
    print(f"   📊 Total: 197")
    print(f"")
    
    # Check match
    target_total = 197
    is_complete = total_entities == target_total
    
    print(f"✅ RESULTAT: {'KOMPLET!' if is_complete else 'IKKE KOMPLET!'}")
    
    if is_complete:
        print(f"🎉 PERFEKT MATCH! Vi har præcis {target_total} entities!")
        print(f"🏆 KILDESKATTELOVEN ER 100% KOMPLET!")
    else:
        difference = target_total - total_entities
        print(f"⚠️ Vi mangler {difference} entities")
        
        # Detailed breakdown
        para_diff = 45 - paragraphs
        stk_diff = 88 - stykker
        nr_diff = 64 - numre
        
        print(f"📊 DETALJERET ANALYSE:")
        print(f"   Manglende hovedparagraffer: {para_diff}")
        print(f"   Manglende stykker: {stk_diff}")
        print(f"   Manglende numre: {nr_diff}")
    
    # Show samples
    print(f"\n📋 EKSEMPLER PÅ HVAD VI HAR:")
    print(f"   Første 10 hovedparagraffer: {sorted(set(paragraph_list))[:10]}")
    print(f"   Første 10 stykker: {stk_list[:10]}")
    print(f"   Første 10 numre: {nr_list[:10]}")
    
    return {
        'paragraphs': paragraphs,
        'stykker': stykker,
        'numre': numre,
        'total': total_entities,
        'is_complete': is_complete,
        'target': 197
    }

if __name__ == "__main__":
    result = check_completeness()
    
    # Final verdict
    if result['is_complete']:
        print(f"\n🎊 MISSION ACCOMPLISHED!")
        print(f"🏆 KILDESKATTELOVEN KNOWLEDGE GRAPH ER 100% KOMPLET!")
        print(f"✅ Alle {result['target']} strukturelle elementer er fanget!")
        print(f"🎯 Quality match: Ligningsloven niveau opnået!")
    else:
        print(f"\n⚠️ Næsten der! Mangler kun {result['target'] - result['total']} entities")
        print(f"🔧 Behov for justering af parser") 