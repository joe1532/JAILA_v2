import json

print("Indlæser data...")

try:
    with open('kildeskatteloven_FIXED_NUMRE_20250611_134545.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"Data indlæst: {len(data['entities'])} entities")
except Exception as e:
    print(f"Fejl ved indlæsning: {e}")
    exit(1)

# Find paragraffer med numre direkte under (ikke under stykker)
direct_numre = {}
all_numre = []

for e in data['entities']:
    if e['type'] == 'nummer':
        all_numre.append(e)
        if e['stykke'] is None:  # Direkte under hovedparagraf
            para = e['paragraph']
            if para not in direct_numre:
                direct_numre[para] = []
            direct_numre[para].append(e['nummer'])

print(f"Total numre fundet: {len(all_numre)}")
print(f"Numre direkte under hovedparagraffer: {sum(len(v) for v in direct_numre.values())}")

print('\n=== PARAGRAFFER MED NUMRE DIREKTE UNDER HOVEDPARAGRAF ===')
if direct_numre:
    for para in sorted(direct_numre.keys()):
        numre = sorted(direct_numre[para], key=lambda x: int(x) if x.isdigit() else ord(x))
        print(f'§ {para}: {len(numre)} numre ({numre})')
else:
    print("Ingen paragraffer med direkte numre fundet")

print(f'\nTotal paragraffer med direkte numre: {len(direct_numre)}')

# Show a few examples of all numre for debugging
print('\n=== EKSEMPLER PÅ ALLE NUMRE (første 10) ===')
for i, e in enumerate(all_numre[:10]):
    stykke_info = f"stk. {e['stykke']}" if e['stykke'] else "direkte under §"
    print(f"§ {e['paragraph']}, {stykke_info}, nr. {e['nummer']}")

# Check specifically for § 1
para_1_numre = [e for e in all_numre if e['paragraph'] == 1]
print(f'\n=== § 1 NUMRE ===')
for e in para_1_numre:
    stykke_info = f"stk. {e['stykke']}" if e['stykke'] else "direkte"
    print(f"§ 1, {stykke_info}, nr. {e['nummer']}")

# Also check the previous version to see what was missed
print('\n=== SAMMENLIGNING MED TIDLIGERE VERSION ===')
try:
    with open('kildeskatteloven_NO_DUPLICATES_20250611_133255.json', 'r', encoding='utf-8') as f:
        old_data = json.load(f)
    
    old_direct_numre = {}
    for e in old_data['entities']:
        if e['type'] == 'nummer' and e['stykke'] is None:
            para = e['paragraph']
            if para not in old_direct_numre:
                old_direct_numre[para] = []
            old_direct_numre[para].append(e['nummer'])
    
    print(f'Tidligere version: {len(old_direct_numre)} paragraffer med direkte numre')
    print(f'Ny version: {len(direct_numre)} paragraffer med direkte numre')
    print(f'Forskel: +{len(direct_numre) - len(old_direct_numre)} paragraffer')
    
    # Show what was added
    new_paragraphs = set(direct_numre.keys()) - set(old_direct_numre.keys())
    if new_paragraphs:
        print(f'Nye paragraffer med direkte numre: {sorted(new_paragraphs)}')
        
except FileNotFoundError:
    print('Kunne ikke finde tidligere version til sammenligning') 