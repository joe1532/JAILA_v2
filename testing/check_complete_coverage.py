import re
import json

def analyze_complete_kildeskatteloven():
    """Analyze COMPLETE coverage of Kildeskatteloven"""
    
    print("🔍 COMPLETE KILDESKATTELOVEN ANALYSIS")
    print("=" * 50)
    
    # Read the source file
    with open('Kildeskatteloven (LBK nr 117 af 29-01-2016).md', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Find ALL paragraphs in the source
    paragraphs = re.findall(r'§\s*(\d+(?:\s*[A-Z])?)', content)
    unique_paragraphs = sorted(set(paragraphs), key=lambda x: (int(re.findall(r'\d+', x)[0]), x))
    
    print(f"📋 TOTAL PARAGRAFFER I KILDESKATTELOVEN: {len(unique_paragraphs)}")
    print(f"📋 Første 20 paragraffer: {unique_paragraphs[:20]}")
    if len(unique_paragraphs) > 20:
        print(f"📋 Sidste 10 paragraffer: {unique_paragraphs[-10:]}")
    
    # Find ALL stykker
    stykker = re.findall(r'Stk\.\s*(\d+)', content)
    print(f"📋 TOTAL STYKKER: {len(stykker)}")
    
    # Find ALL numre 
    numre = re.findall(r'^\s*(\d+)\)\s', content, re.MULTILINE)
    print(f"📋 TOTAL NUMRE: {len(numre)}")
    
    # Load our generated data
    with open('kildeskatteloven_PERFECT_100_PERCENT_20250611_122715.json', 'r', encoding='utf-8') as f:
        our_data = json.load(f)
    
    # Extract paragraphs from our data
    our_entities = our_data['entities']
    our_paragraphs = set()
    our_stykker = 0
    our_numre = 0
    
    for entity in our_entities:
        if entity.get('metadata', {}).get('paragraph'):
            our_paragraphs.add(entity['metadata']['paragraph'])
        if entity.get('metadata', {}).get('stk'):
            our_stykker += 1
        if entity.get('metadata', {}).get('nr'):
            our_numre += 1
    
    our_paragraphs = sorted(our_paragraphs, key=lambda x: (int(re.findall(r'\d+', x)[0]) if re.findall(r'\d+', x) else 0, x))
    
    print(f"\n🎯 HVAD VI HAR FANGET:")
    print(f"📋 Paragraffer fanget: {len(our_paragraphs)}/{len(unique_paragraphs)}")
    print(f"📋 Vores paragraffer: {our_paragraphs[:20]}")
    print(f"📋 Stykker fanget: {our_stykker}")
    print(f"📋 Numre fanget: {our_numre}")
    
    # Find missing paragraphs
    missing_paragraphs = set(unique_paragraphs) - set(our_paragraphs)
    if missing_paragraphs:
        missing_sorted = sorted(missing_paragraphs, key=lambda x: (int(re.findall(r'\d+', x)[0]) if re.findall(r'\d+', x) else 0, x))
        print(f"\n❌ MANGLENDE PARAGRAFFER ({len(missing_paragraphs)}):")
        print(f"📋 Mangler: {missing_sorted}")
        
        # Show some examples of what we're missing
        print(f"\n🔍 EKSEMPLER PÅ MANGLENDE PARAGRAFFER:")
        for para in missing_sorted[:10]:
            # Find context for this paragraph
            pattern = f'§\\s*{re.escape(para)}'
            match = re.search(pattern + r'[^\n]*', content)
            if match:
                print(f"   § {para}: {match.group()[:100]}...")
    else:
        print(f"\n✅ ALLE PARAGRAFFER FANGET!")
    
    # Coverage analysis
    paragraph_coverage = len(our_paragraphs) / len(unique_paragraphs) * 100
    print(f"\n📊 COVERAGE ANALYSE:")
    print(f"   📋 Paragraf coverage: {paragraph_coverage:.1f}% ({len(our_paragraphs)}/{len(unique_paragraphs)})")
    print(f"   📋 Total entities: {len(our_entities)}")
    
    if paragraph_coverage >= 100:
        print(f"\n🏆 PERFEKT! 100% COVERAGE!")
    elif paragraph_coverage >= 95:
        print(f"\n🎯 NÆSTEN PERFEKT! {paragraph_coverage:.1f}% coverage")
    else:
        print(f"\n⚠️ IKKE KOMPLET! Kun {paragraph_coverage:.1f}% coverage")
        print(f"   Vi mangler {len(missing_paragraphs)} paragraffer")
    
    return {
        'source_paragraphs': len(unique_paragraphs),
        'our_paragraphs': len(our_paragraphs),
        'missing_paragraphs': list(missing_paragraphs) if missing_paragraphs else [],
        'coverage_percent': paragraph_coverage
    }

if __name__ == "__main__":
    result = analyze_complete_kildeskatteloven()
    
    # Final verdict
    if result['coverage_percent'] >= 100:
        print(f"\n🎉 MISSION: FULDFØRT!")
        print(f"✅ Alle {result['source_paragraphs']} paragraffer er med!")
    else:
        print(f"\n⚠️ MISSION: IKKE FULDFØRT!")
        print(f"❌ Vi mangler {len(result['missing_paragraphs'])} paragraffer")
        print(f"📋 Manglende: {result['missing_paragraphs'][:10]}...") 