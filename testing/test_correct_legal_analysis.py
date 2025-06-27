#!/usr/bin/env python3
"""
Test korrekte juridiske bestemmelser for sagen
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.search import SearchEngine

def test_correct_legal_analysis():
    """Test søgning efter faktisk relevante bestemmelser"""
    
    # Korrekte juridiske fokusområder
    searches = [
        {
            'focus': 'Fuld skattepligt',
            'target': '§ 1 KSL', 
            'query': 'fuld skattepligt bopæl Danmark § 1 Kildeskatteloven'
        },
        {
            'focus': 'Bundfradrag helårsbolig',
            'target': '§ 15 P LL',
            'query': 'bundfradrag helårsbolig udlejning § 15 P Ligningsloven'
        },
        {
            'focus': '4-månederskrav',
            'target': '§ 15 P stk. 4 LL',
            'query': '4 måneder udlejning bundfradrag samme person § 15 P stk. 4'
        },
        {
            'focus': 'Udlandsfradrag',
            'target': '§ 9 E LL',
            'query': 'fradrag udlandsarbejde lønindkomst § 9 E Ligningsloven'
        },
        {
            'focus': 'Indberetning platform',
            'target': 'Indberetningsregler',
            'query': 'platform indberetning lejeindtægt udlejning'
        },
        {
            'focus': 'DBO Tyskland',
            'target': 'Dobbeltbeskatningsoverenskomst',
            'query': 'dobbeltbeskatning Tyskland arbejde udlandet'
        }
    ]
    
    print("TEST AF KORREKTE JURIDISKE BESTEMMELSER")
    print("=" * 60)
    print("Fokus på faktisk relevante paragraffer for sagen")
    print()
    
    try:
        search_engine = SearchEngine(verbose=True)
        
        if not search_engine.test_connection():
            print("❌ Weaviate connection failed")
            return
        
        all_results = {}
        
        for search in searches:
            focus = search['focus']
            target = search['target']
            query = search['query']
            
            print(f"🔍 FOKUS: {focus}")
            print(f"Søger efter: {target}")
            print(f"Query: {query}")
            print("-" * 50)
            
            chunks = search_engine.search(query, limit=3, search_type="auto")
            
            if chunks:
                relevant_found = False
                for i, chunk in enumerate(chunks, 1):
                    paragraph = chunk.get('paragraph', 'N/A')
                    law_number = chunk.get('law_number', 'N/A')
                    source_file = chunk.get('source_file', 'N/A')
                    
                    # Determine source law
                    if 'LBK nr. 55' in law_number:
                        source_law = "Kildeskatteloven"
                    elif 'LBK nr. 42' in law_number:
                        source_law = "Ligningsloven"
                    elif 'Ligningsloven' in source_file:
                        source_law = "Ligningsloven"
                    else:
                        source_law = source_file
                    
                    content = chunk.get('text', '')[:200] + "..." if len(chunk.get('text', '')) > 200 else chunk.get('text', '')
                    distance = chunk.get('distance', 0)
                    
                    print(f"  {i}. {source_law} {paragraph} (distance: {distance:.3f})")
                    print(f"     {content}")
                    
                    # Check if target found
                    if target == '§ 1 KSL' and '§ 1' in paragraph and source_law == 'Kildeskatteloven':
                        print(f"     🎯 FOUND: {target}")
                        relevant_found = True
                    elif target == '§ 15 P LL' and '§ 15 P' in paragraph and source_law == 'Ligningsloven':
                        print(f"     🎯 FOUND: {target}")
                        relevant_found = True
                    elif target == '§ 15 P stk. 4 LL' and '§ 15 P' in paragraph and 'stk. 4' in content:
                        print(f"     🎯 FOUND: {target}")
                        relevant_found = True
                    elif target == '§ 9 E LL' and '§ 9 E' in paragraph and source_law == 'Ligningsloven':
                        print(f"     🎯 FOUND: {target}")
                        relevant_found = True
                    
                    print()
                
                all_results[focus] = {
                    'found': relevant_found,
                    'chunks': len(chunks)
                }
            else:
                print(f"  ❌ Ingen resultater fundet")
                all_results[focus] = {
                    'found': False,
                    'chunks': 0
                }
                
            print("\n" + "="*60 + "\n")
        
        # Analysis
        print("📊 RESULTAT ANALYSE")
        print("=" * 40)
        
        found_count = 0
        total_count = len([r for r in searches if r['target'].startswith('§')])  # Only count paragraph targets
        
        for focus, result in all_results.items():
            status = "✅ FUNDET" if result['found'] else "❌ MANGLER"
            chunks = result['chunks']
            print(f"{status} {focus} ({chunks} chunks)")
            if result['found']:
                found_count += 1
        
        coverage = (found_count / total_count) * 100 if total_count > 0 else 0
        
        print(f"\nJuridisk coverage: {found_count}/{total_count} ({coverage:.0f}%)")
        
        # Key legal assessment
        print(f"\n🏛️ JURIDISK VURDERING:")
        print("-" * 30)
        
        if all_results.get('Fuld skattepligt', {}).get('found'):
            print("✅ Skattepligt: Person er fuldt skattepligtig i Danmark")
        else:
            print("❌ Skattepligt: Grundlag for skattepligt ikke fundet")
            
        if all_results.get('Bundfradrag helårsbolig', {}).get('found'):
            print("✅ Bundfradrag: § 15 P gælder for helårsbolig udlejning")
        else:
            print("❌ Bundfradrag: § 15 P bestemmelse ikke fundet")
            
        if all_results.get('4-månederskrav', {}).get('found'):
            print("✅ Betingelser: 4-månederskrav for bundfradrag identificeret")
        else:
            print("⚠️ Betingelser: 4-månederskrav muligvis ikke identificeret")
            
        if all_results.get('Udlandsfradrag', {}).get('found'):
            print("✅ Udlandsfradrag: § 9 E fradrag for arbejde i Tyskland")
        else:
            print("❌ Udlandsfradrag: § 9 E bestemmelse ikke fundet")
            
        # Overall assessment
        if coverage >= 75:
            print(f"\n🎉 EXCELLENT juridisk dækning - systemet finder de kritiske bestemmelser!")
        elif coverage >= 50:
            print(f"\n✅ ADEQUATE juridisk dækning - de fleste kritiske bestemmelser fundet")
        else:
            print(f"\n⚠️ INADEQUATE juridisk dækning - væsentlige bestemmelser mangler")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_correct_legal_analysis() 