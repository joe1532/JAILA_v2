import json

print("=== PROBLEM 1: STYKKE NULL MEN ALIASES ANTAGER STK. 1 ===")

with open('kildeskatteloven_WITH_ALIASES_20250611_135655.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

para1_nr2 = next((e for e in data['entities'] if e['paragraph'] == 1 and e['nummer'] == '2'), None)
if para1_nr2:
    print(f"§ 1, nr. 2 - stykke: {para1_nr2['stykke']}")
    stk1_aliases = [a for a in para1_nr2['aliases'] if 'stk. 1' in a]
    print(f"Men aliases antager stk. 1: {stk1_aliases}")
    print("INKONSISTENS: stykke er None, men aliases refererer til stk. 1")

print("\n=== PROBLEM 2: MANGLENDE GRÆNSEGÆNGERE (§ 5A-5D) ===")

# Check om vi har § 5A, 5B, 5C, 5D (grænsegængere)
graensegaenger_entities = [e for e in data['entities'] 
                          if e['paragraph'] in [5] and 
                          e.get('paragraph_letter') in ['A', 'B', 'C', 'D']]

print(f"Fundet grænsegængere entities: {len(graensegaenger_entities)}")

# Check i original fil
print("\n=== TJEK I ORIGINAL FIL ===")
try:
    with open('Kildeskatteloven (LBK nr 117 af 29-01-2016).md', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Find afsnit I A
    if "Afsnit I A" in content:
        print("✓ 'Afsnit I A' fundet i original fil")
        
        # Find § 5A, 5B, 5C, 5D
        import re
        para_5a = re.search(r'§ 5 A\.', content)
        para_5b = re.search(r'§ 5 B\.', content)
        para_5c = re.search(r'§ 5 C\.', content)
        para_5d = re.search(r'§ 5 D\.', content)
        
        print(f"§ 5 A fundet: {para_5a is not None}")
        print(f"§ 5 B fundet: {para_5b is not None}")
        print(f"§ 5 C fundet: {para_5c is not None}")
        print(f"§ 5 D fundet: {para_5d is not None}")
        
        if para_5a:
            print(f"§ 5 A position: linje ~{content[:para_5a.start()].count(chr(10)) + 1}")
    else:
        print("✗ 'Afsnit I A' IKKE fundet i original fil")
        
except FileNotFoundError:
    print("Original fil ikke fundet")

print("\n=== KONKLUSION ===")
print("1. Stykke-inkonsistens: numre direkte under § burde have stykke=1 ELLER aliases skal ikke referere til stk. 1")
print("2. Grænsegængere mangler: § 5A-5D er ikke parsed (sub-paragraffer med bogstaver)") 