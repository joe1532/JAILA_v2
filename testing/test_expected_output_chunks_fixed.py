#!/usr/bin/env python3
"""
Test forventede output chunks for aktieoptioner - FIXED VERSION
"""

import os
import sys
import re

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.search import SearchEngine

def normalize_paragraph_format(paragraph_text: str) -> str:
    """Normalize paragraph format for consistent matching"""
    if not paragraph_text:
        return ""
    
    # Remove extra spaces from paragraph references
    # "§ 7 P" -> "§ 7P"
    # "§ 15 A" -> "§ 15A"
    normalized = re.sub(r'§\s*(\d+)\s*([A-ZÅ]+)', r'§ \1\2', paragraph_text)
    return normalized.strip()

def check_target_match(target: str, found_paragraphs: set) -> bool:
    """Check if target matches any found paragraph with normalized formatting"""
    # Normalize target
    target_normalized = normalize_paragraph_format(target)
    
    # Check against all found paragraphs (also normalized)
    for found_para in found_paragraphs:
        found_normalized = normalize_paragraph_format(found_para)
        
        # Extract just the paragraph part for comparison
        if target_normalized.startswith('LL '):
            target_para = target_normalized[3:]  # Remove "LL "
        elif target_normalized.startswith('KSL '):
            target_para = target_normalized[4:]  # Remove "KSL "
        elif target_normalized.startswith('ABL '):
            target_para = target_normalized[4:]  # Remove "ABL "
        elif target_normalized.startswith('SSL '):
            target_para = target_normalized[4:]  # Remove "SSL "
        else:
            target_para = target_normalized
        
        # Check if target paragraph is in found paragraph
        if target_para in found_normalized:
            return True
    
    return False

def test_fixed_expected_output():
    """Test forventede delspørgsmål med fixed target matching"""
    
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
    
    print("FIXED TEST AF FORVENTEDE OUTPUT CHUNKS")
    print("=" * 50)
    print("Med normaliseret paragraf matching")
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
                    
                    content = chunk.get('text', '')[:80] + "..." if len(chunk.get('text', '')) > 80 else chunk.get('text', '')
                    distance = chunk.get('distance', 0)
                    
                    found_para = f"{source_law} {paragraph}"
                    found_paragraphs.add(found_para)
                    
                    print(f"  {i}. {found_para} (distance: {distance:.3f})")
                    print(f"     Content: {content}")
            else:
                print("❌ Ingen chunks fundet")
            
            # Check targets hit WITH FIXED MATCHING
            print(f"\n📊 TARGET ANALYSE (FIXED):")
            targets_hit = 0
            
            for target in targets:
                found = check_target_match(target, found_paragraphs)
                
                if found:
                    print(f"  ✅ {target} - FUNDET")
                    targets_hit += 1
                else:
                    print(f"  ❌ {target} - MANGLER")
                    # Debug info
                    print(f"      Target normalized: {normalize_paragraph_format(target)}")
                    print(f"      Found paragraphs: {list(found_paragraphs)}")
            
            hit_rate = (targets_hit / len(targets)) * 100 if targets else 0
            print(f"  Hit rate: {targets_hit}/{len(targets)} ({hit_rate:.0f}%)")
            
            # Store results
            subquery_result = {
                'id': sq_id,
                'targets_hit': targets_hit,
                'hit_rate': hit_rate,
                'chunks_found': len(chunks)
            }
            
            overall_results['subquery_results'].append(subquery_result)
            overall_results['total_targets'] += len(targets)
            overall_results['targets_found'] += targets_hit
            
            print("\n" + "="*60 + "\n")
        
        # Overall analysis
        print("📈 FIXED OVERALL ANALYSE")
        print("=" * 30)
        
        total_targets = overall_results['total_targets']
        total_found = overall_results['targets_found']
        overall_hit_rate = (total_found / total_targets) * 100 if total_targets else 0
        
        print(f"Total targets: {total_targets}")
        print(f"Targets found: {total_found}")
        print(f"Overall hit rate: {overall_hit_rate:.0f}%")
        
        print(f"\nSubquery performance:")
        for result in overall_results['subquery_results']:
            print(f"  Q{result['id']}: {result['hit_rate']:.0f}% ({result['targets_hit']}/{len(expected_subqueries[result['id']-1]['targets'])} targets)")
        
        # Assessment
        if overall_hit_rate >= 80:
            print(f"\n🎉 EXCELLENT: Høj hit rate efter fix!")
        elif overall_hit_rate >= 60:
            print(f"\n✅ GOOD: Tilfredsstillende performance")
        elif overall_hit_rate >= 40:
            print(f"\n⚠️ MODERATE: Stadig forbedringspotentiale")
        else:
            print(f"\n❌ POOR: Systemet finder ikke de forventede bestemmelser")
        
        # Sammenligning
        print(f"\n📊 SAMMENLIGNING:")
        print(f"Før fix: 0% (formatting mismatch)")
        print(f"Efter fix: {overall_hit_rate:.0f}%")
        print(f"Forbedring: +{overall_hit_rate:.0f} procentpoint")
        
        return overall_hit_rate
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 0

if __name__ == "__main__":
    test_fixed_expected_output() 