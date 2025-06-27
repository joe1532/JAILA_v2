#!/usr/bin/env python3
"""
Check for duplicates in Kildeskatteloven parsing results
"""

import json
from collections import Counter

def check_duplicates(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Check for duplicate paragraph numbers
    hovedparagraffer = [e for e in data['entities'] if e['type'] == 'hovedparagraf']
    paragraph_numbers = [e['paragraph'] for e in hovedparagraffer]

    print('=== CHECKING FOR DUPLICATES ===')
    print(f'Total hovedparagraffer found: {len(paragraph_numbers)}')
    print(f'Unique paragraph numbers: {len(set(paragraph_numbers))}')

    if len(paragraph_numbers) != len(set(paragraph_numbers)):
        print('⚠ DUPLICATES FOUND!')
        counts = Counter(paragraph_numbers)
        duplicates = [num for num, count in counts.items() if count > 1]
        print(f'Duplicate paragraph numbers: {duplicates}')
        for dup in duplicates:
            print(f'  § {dup} appears {counts[dup]} times')
    else:
        print('✅ NO DUPLICATES - all paragraph numbers are unique')

    print(f'\nParagraph numbers found: {sorted(paragraph_numbers)}')
    
    # Also check stykker and numre for duplicates within each paragraph
    print('\n=== CHECKING STYKKER AND NUMRE ===')
    stykker = [e for e in data['entities'] if e['type'] == 'stykke']
    numre = [e for e in data['entities'] if e['type'] == 'nummer']
    
    print(f'Total stykker: {len(stykker)}')
    print(f'Total numre: {len(numre)}')
    
    # Check for duplicate stykker within same paragraph
    stykke_keys = [(e['paragraph'], e['stykke']) for e in stykker]
    stykke_counts = Counter(stykke_keys)
    stykke_duplicates = [key for key, count in stykke_counts.items() if count > 1]
    
    if stykke_duplicates:
        print('⚠ DUPLICATE STYKKER FOUND!')
        for para, stk in stykke_duplicates:
            print(f'  § {para}, stk. {stk} appears {stykke_counts[(para, stk)]} times')
    else:
        print('✅ NO DUPLICATE STYKKER')
    
    # Check for duplicate numre within same stykke
    nummer_keys = [(e['paragraph'], e['stykke'], e['nummer']) for e in numre]
    nummer_counts = Counter(nummer_keys)
    nummer_duplicates = [key for key, count in nummer_counts.items() if count > 1]
    
    if nummer_duplicates:
        print('⚠ DUPLICATE NUMRE FOUND!')
        for para, stk, nr in nummer_duplicates:
            print(f'  § {para}, stk. {stk}, nr. {nr} appears {nummer_counts[(para, stk, nr)]} times')
    else:
        print('✅ NO DUPLICATE NUMRE')

if __name__ == "__main__":
    check_duplicates('kildeskatteloven_FINAL_45_PARAGRAPHS_20250611_132657.json') 