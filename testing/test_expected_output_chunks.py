#!/usr/bin/env python3
"""
Test forventede output chunks for aktieoptioner
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.search import SearchEngine

def test_expected_output():
    """Test forventede delspørgsmål og deres retriever mål"""
    
    # Forventede delspørgsmål med retriever mål
    expected_subqueries = [
        {
            'id': 1,
            'query': 'Hvordan beskattes aktieoptioner, der gives som led i ansættelsesforhold, ifølge Ligningsloven?',
            'targets': ['LL § 7P', 'LL § 28'],
            'begrundelse': 'Beskatning ved tildeling, udnyttelse eller afståelse'
        },
        {
            'id': 2, 
            'query': 'Hvornår anses en gevinst ved udnyttelse af aktieoptioner for at være personlig indkomst, og hvornår kan den være kapitalindkomst?',
            'targets': ['LL § 7P', 'KSL § 1', 'Statsskatteloven § 4'],
            'begrundelse': 'Beskatningsform har betydning for fradrag og skatteprocent'
        },
        {
            'id': 3,
            'query': 'Hvilke betingelser skal være opfyldt for at anvende de skattebegunstigede regler om medarbejderaktier?',
            'targets': ['LL § 7P', 'LL § 7A'],
            'begrundelse': 'Undersøger gunstige regler (bindingsperiode, maks værdi)'
        },
        {
            'id': 4,
            'query': 'Hvordan behandles kursstigninger ved udnyttelse af optioner i et børsnoteret selskab?',
            'targets': ['ABL § 1', 'LL § 7P'],
            'begrundelse': 'Forskel mellem tildelingsværdi og markedsværdi'
        },
        {
            'id': 5,
            'query': 'Er der forskel i beskatningen afhængigt af, om optionerne gives af en dansk eller udenlandsk arbejdsgiver?',
            'targets': ['KSL § 1', 'KSL § 2'],
            'begrundelse': 'Kildeskatteloven og dobbeltbeskatningsregler'
        }
    ]
    
    print("TEST AF FORVENTEDE OUTPUT CHUNKS")
    print("=" * 50)
    print("Tester hvor mange chunks der rammer på forventet output")
    print()
    
    try:
        search_engine = SearchEngine(verbose=False)
        
        if not search_engine.test_connection():
            print("❌ Weaviate connection failed")
            return
        
        overall_results = {
            'total_targets': 0,
            'targets_found': 0,
            'subquery_results': []
        }
        
        for subquery_info in expected_subqueries:
            sq_id = subquery_info['id']
            query = subquery_info['query']
            targets = subquery_info['targets']
            begrundelse = subquery_info['begrundelse']
            
            print(f"🔍 SUBQUERY {sq_id}")
            print(f"Query: {query}")
            print(f"Mål: {', '.join(targets)}")
            print(f"Begrundelse: {begrundelse}")
            print("-" * 50)
            
            # Search for chunks
            chunks = search_engine.search(query, limit=4, search_type="auto")
            
            # Track found paragraphs
            found_paragraphs = set()
            
            if chunks:
                print(f"Found {len(chunks)} chunks:")
                
                for i, chunk in enumerate(chunks, 1):
                    paragraph = chunk.get('paragraph', 'N/A')
                    law_number = chunk.get('law_number', 'N/A')
                    source_file = chunk.get('source_file', 'N/A')
                    search_method = chunk.get('search_method', 'N/A')
                    
                    # Determine source law
                    if 'LBK nr. 55' in law_number:
                        source_law = "KSL"
                    elif 'LBK nr. 42' in law_number:
                        source_law = "LL"
                    elif 'LBK nr. 172' in law_number:
                        source_law = "ABL"
                    elif 'Kildeskatteloven' in source_file:
                        source_law = "KSL"
                    elif 'Ligningsloven' in source_file:
                        source_law = "LL"
                    elif 'Aktieavancebeskatningsloven' in source_file:
                        source_law = "ABL"
                    elif 'Statsskatteloven' in source_file:
                        source_law = "SSL"
                    else:
                        source_law = "Unknown"
                    
                    content = chunk.get('text', '')[:100] + "..." if len(chunk.get('text', '')) > 100 else chunk.get('text', '')
                    distance = chunk.get('distance', 0)
                    
                    found_para = f"{source_law} {paragraph}"
                    found_paragraphs.add(found_para)
                    
                    print(f"  {i}. {found_para} (distance: {distance:.3f})")
                    print(f"     Method: {search_method}")
                    print(f"     Content: {content}")
            else:
                print("❌ Ingen chunks fundet")
            
            # Check targets hit
            print(f"\n📊 TARGET ANALYSE:")
            targets_hit = 0
            
            for target in targets:
                # Normalize target format for comparison
                target_normalized = target.replace('§ ', '§ ')
                
                # Check if target is found
                found = False
                for found_para in found_paragraphs:
                    if target_normalized in found_para:
                        found = True
                        break
                
                if found:
                    print(f"  ✅ {target} - FUNDET")
                    targets_hit += 1
                else:
                    print(f"  ❌ {target} - MANGLER")
            
            hit_rate = (targets_hit / len(targets)) * 100 if targets else 0
            print(f"  Hit rate: {targets_hit}/{len(targets)} ({hit_rate:.0f}%)")
            
            # Store results
            subquery_result = {
                'id': sq_id,
                'query': query,
                'targets': targets,
                'targets_hit': targets_hit,
                'hit_rate': hit_rate,
                'chunks_found': len(chunks),
                'found_paragraphs': list(found_paragraphs)
            }
            
            overall_results['subquery_results'].append(subquery_result)
            overall_results['total_targets'] += len(targets)
            overall_results['targets_found'] += targets_hit
            
            print("\n" + "="*70 + "\n")
        
        # Overall analysis
        print("📈 OVERALL ANALYSE")
        print("=" * 30)
        
        total_targets = overall_results['total_targets']
        total_found = overall_results['targets_found']
        overall_hit_rate = (total_found / total_targets) * 100 if total_targets else 0
        
        print(f"Total targets: {total_targets}")
        print(f"Targets found: {total_found}")
        print(f"Overall hit rate: {overall_hit_rate:.0f}%")
        
        print(f"\n📊 SUBQUERY PERFORMANCE:")
        for result in overall_results['subquery_results']:
            print(f"  Q{result['id']}: {result['hit_rate']:.0f}% ({result['targets_hit']}/{len(result['targets'])} targets)")
        
        # Key findings
        print(f"\n🎯 KEY FINDINGS:")
        print("-" * 20)
        
        # Check for critical provisions
        critical_found = []
        critical_missing = []
        
        all_found_paragraphs = set()
        for result in overall_results['subquery_results']:
            all_found_paragraphs.update(result['found_paragraphs'])
        
        key_provisions = ['LL § 7P', 'LL § 28', 'ABL § 1', 'KSL § 1']
        
        for provision in key_provisions:
            found = any(provision in para for para in all_found_paragraphs)
            if found:
                critical_found.append(provision)
            else:
                critical_missing.append(provision)
        
        if critical_found:
            print(f"✅ Kritiske bestemmelser fundet: {', '.join(critical_found)}")
        
        if critical_missing:
            print(f"❌ Kritiske bestemmelser mangler: {', '.join(critical_missing)}")
        
        # Assessment
        if overall_hit_rate >= 80:
            print(f"\n🎉 EXCELLENT: Meget høj hit rate på forventede targets!")
        elif overall_hit_rate >= 60:
            print(f"\n✅ GOOD: Tilfredsstillende hit rate")
        elif overall_hit_rate >= 40:
            print(f"\n⚠️ MODERATE: Kan forbedres")
        else:
            print(f"\n❌ POOR: Lav hit rate - systemet finder ikke forventede bestemmelser")
        
        # Special concept recognition
        print(f"\n🔍 BEGREBSGENKENDELSE:")
        print("-" * 25)
        
        concept_mapping = {
            'Medarbejderaktier': 'LL § 7P',
            'Aktieoptioner': 'LL § 28 eller ABL',
            'Personlig vs kapitalindkomst': 'KSL § 1 eller SSL § 4'
        }
        
        for concept, expected in concept_mapping.items():
            print(f"• {concept} → {expected}")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_expected_output() 