#!/usr/bin/env python3
"""
Test hybrid decomposition prompt - kombinerer neutral og juridisk tilgang
"""

import os
import sys
import openai
import re

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.search import SearchEngine

# Hybrid decomposition prompt - kombinerer styrker
HYBRID_DECOMPOSITION_PROMPT = """
Du er en intelligent assistent, der hjælper med at omformulere komplekse juridiske spørgsmål til flere mindre, søgbare delspørgsmål. Målet er at gøre hvert delspørgsmål optimalt til retrieval i et juridisk dokumentkorpus.

**Din opgave er:**

1. Identificér de centrale juridiske elementer i hovedspørgsmålet (person, handling, kontekst, juridisk problemstilling).
2. Del spørgsmålet op i præcise, søgbare delspørgsmål – ét pr. juridisk aspekt.
3. Brug naturligt, klart sprog der er optimeret til søgning.
4. Fokusér på konkrete juridiske situationer frem for abstrakte principper.
5. Undgå overlap mellem delspørgsmålene - hver skal afdække et unikt aspekt.
6. Begræns til 3-5 delspørgsmål for at holde fokus.

**Outputformat:**

1. **Spørgsmål:** [Præcist formuleret søgbart spørgsmål]
   - **Juridisk fokus:** [Hvilken juridisk problemstilling dette afdækker]
2. …

Formulér spørgsmål så de kan besvares direkte ud fra specifikke juridiske regler. Undgå hypotetiske eksempler og overlapning.

**Start nu.**
"""

def normalize_paragraph_format(paragraph_text: str) -> str:
    """Normalize paragraph format for consistent matching"""
    if not paragraph_text:
        return ""
    normalized = re.sub(r'§\s*(\d+)\s*([A-ZÅ]+)', r'§ \1\2', paragraph_text)
    return normalized.strip()

def check_target_match(target: str, found_paragraphs: set) -> bool:
    """Check if target matches any found paragraph with normalized formatting"""
    target_normalized = normalize_paragraph_format(target)
    
    for found_para in found_paragraphs:
        found_normalized = normalize_paragraph_format(found_para)
        
        # Extract just the paragraph part for comparison
        if target_normalized.startswith('LL '):
            target_para = target_normalized[3:]
        elif target_normalized.startswith('KSL '):
            target_para = target_normalized[4:]
        elif target_normalized.startswith('ABL '):
            target_para = target_normalized[4:]
        else:
            target_para = target_normalized
        
        if target_para in found_normalized:
            return True
    
    return False

def test_hybrid_decomposition():
    """Test hybrid decomposition prompt"""
    
    test_cases = [
        {
            'name': 'Udstationering',
            'query': 'En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?',
            'expected_targets': ['KSL § 1', 'LL § 15P', 'LL § 9E'],
        },
        {
            'name': 'Aktieoptioner', 
            'query': 'En dansk skatteborger modtager aktieoptioner som en del af sin aflønning i et børsnoteret selskab. Optionerne udnyttes tre år senere, hvor aktiekursen er steget markant. Hvordan skal denne gevinst beskattes ifølge Ligningsloven og Kildeskatteloven, og hvilke betingelser gælder for at anvende reglerne om medarbejderaktier?',
            'expected_targets': ['LL § 7P', 'ABL § 1', 'KSL § 1'],
        }
    ]
    
    print("TEST AF HYBRID DECOMPOSITION PROMPT")
    print("=" * 60)
    print("Kombinerer neutral sprog med juridisk præcision")
    print()
    
    try:
        openai_client = openai.OpenAI()
        search_engine = SearchEngine(verbose=False)
        
        overall_results = []
        
        for test_case in test_cases:
            case_name = test_case['name']
            query = test_case['query']
            expected_targets = test_case['expected_targets']
            
            print(f"🔍 TEST CASE: {case_name}")
            print(f"Query: {query}")
            print("-" * 60)
            
            # Generate decomposition
            full_prompt = f"{HYBRID_DECOMPOSITION_PROMPT}\n\nSpørgsmål:\n{query}"
            
            response = openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": full_prompt}],
                temperature=0.1,
                max_tokens=800
            )
            
            decomposition_text = response.choices[0].message.content.strip()
            
            print(f"📝 GENEREREDE DELSPØRGSMÅL:")
            print(decomposition_text)
            print()
            
            # Parse subqueries
            subqueries = []
            lines = decomposition_text.split('\n')
            
            for line in lines:
                line = line.strip()
                if line.startswith('**Spørgsmål:**') or (line.startswith('1.') and '**Spørgsmål:**' in line):
                    # Extract the question part
                    if '**Spørgsmål:**' in line:
                        question = line.split('**Spørgsmål:**')[1].strip()
                        if question.startswith('[') and question.endswith(']'):
                            question = question[1:-1]
                        subqueries.append(question)
                elif re.match(r'^\d+\.\s*\*\*Spørgsmål:\*\*', line):
                    # Pattern: "2. **Spørgsmål:** [question]"
                    question = re.sub(r'^\d+\.\s*\*\*Spørgsmål:\*\*\s*', '', line)
                    if question.startswith('[') and question.endswith(']'):
                        question = question[1:-1]
                    subqueries.append(question)
            
            print(f"🔍 PARSED SUBQUERIES ({len(subqueries)}):")
            for i, sq in enumerate(subqueries, 1):
                print(f"  {i}. {sq}")
            print()
            
            # Test against search system
            all_found_paragraphs = set()
            
            print(f"📚 CHUNK RETRIEVAL:")
            for i, subquery in enumerate(subqueries, 1):
                print(f"\nSubquery {i}: {subquery}")
                
                chunks = search_engine.search(subquery, limit=3, search_type="auto")
                
                if chunks:
                    for j, chunk in enumerate(chunks, 1):
                        paragraph = chunk.get('paragraph', 'N/A')
                        law_number = chunk.get('law_number', 'N/A')
                        
                        # Determine source law
                        if 'LBK nr. 55' in law_number:
                            source_law = "KSL"
                        elif 'LBK nr. 42' in law_number:
                            source_law = "LL"
                        elif 'LBK nr. 172' in law_number:
                            source_law = "ABL"
                        else:
                            source_law = "Unknown"
                        
                        found_para = f"{source_law} {paragraph}"
                        all_found_paragraphs.add(found_para)
                        
                        content = chunk.get('text', '')[:60] + "..." if len(chunk.get('text', '')) > 60 else chunk.get('text', '')
                        print(f"    {j}. {found_para}: {content}")
                else:
                    print(f"    ❌ Ingen chunks fundet")
            
            # Evaluate against expected targets
            print(f"\n📊 TARGET EVALUATION:")
            targets_found = 0
            
            for target in expected_targets:
                found = check_target_match(target, all_found_paragraphs)
                if found:
                    print(f"  ✅ {target} - FUNDET")
                    targets_found += 1
                else:
                    print(f"  ❌ {target} - MANGLER")
            
            hit_rate = (targets_found / len(expected_targets)) * 100 if expected_targets else 0
            
            case_result = {
                'name': case_name,
                'subqueries_count': len(subqueries),
                'targets_found': targets_found,
                'total_targets': len(expected_targets),
                'hit_rate': hit_rate,
                'found_paragraphs': list(all_found_paragraphs)
            }
            
            overall_results.append(case_result)
            
            print(f"  Hit rate: {targets_found}/{len(expected_targets)} ({hit_rate:.0f}%)")
            print("\n" + "="*70 + "\n")
        
        # Overall analysis
        print("📈 HYBRID DECOMPOSITION PERFORMANCE")
        print("=" * 50)
        
        for result in overall_results:
            print(f"\n{result['name']}:")
            print(f"  Delspørgsmål genereret: {result['subqueries_count']}")
            print(f"  Target hit rate: {result['hit_rate']:.0f}%")
            print(f"  Fundet paragraffer: {len(result['found_paragraphs'])}")
        
        # Compare with previous approaches
        print(f"\n🔄 SAMMENLIGNING MED ANDRE TILGANGE:")
        print("-" * 40)
        
        print("UDSTATIONERING:")
        print("  Hybrid metode (original): 50%")
        print("  Juridisk prompt:          83%") 
        print("  Neutral prompt:           100%")
        udst_result = next(r for r in overall_results if r['name'] == 'Udstationering')
        print(f"  Ny hybrid prompt:         {udst_result['hit_rate']:.0f}%")
        
        print("\nAKTIEOPTIONER:")
        print("  Original (før fix):       0%")
        print("  Efter fix:                36%")
        print("  Neutral prompt:           33%")
        aktie_result = next(r for r in overall_results if r['name'] == 'Aktieoptioner')
        print(f"  Ny hybrid prompt:         {aktie_result['hit_rate']:.0f}%")
        
        # Final assessment
        avg_hit_rate = sum(r['hit_rate'] for r in overall_results) / len(overall_results)
        print(f"\nGennmsnitlig hybrid performance: {avg_hit_rate:.0f}%")
        
        # Compare with all approaches
        comparison = {
            'Hybrid (original)': 50,  # rough estimate
            'Juridisk prompt': 60,    # (83+36)/2
            'Neutral prompt': 66,     # (100+33)/2  
            'Ny hybrid prompt': avg_hit_rate
        }
        
        print(f"\n🏆 PERFORMANCE RANKING:")
        sorted_approaches = sorted(comparison.items(), key=lambda x: x[1], reverse=True)
        for i, (approach, score) in enumerate(sorted_approaches, 1):
            emoji = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else "📊"
            print(f"  {emoji} {approach}: {score:.0f}%")
        
        # Recommendation
        best_approach = sorted_approaches[0][0]
        best_score = sorted_approaches[0][1]
        
        print(f"\n🎯 ANBEFALING:")
        print(f"  {best_approach} er den bedste tilgang med {best_score:.0f}% performance")
        
        if best_approach == 'Ny hybrid prompt':
            print("  ✅ Den nye hybrid approach er optimal!")
            print("  📋 Kombinerer naturligt sprog med juridisk præcision")
        elif best_approach == 'Neutral prompt':
            print("  ✅ Neutral tilgang er bedst - brug den!")
            print("  📋 Naturligt sprog og bred afdækning fungerer godt")
        else:
            print(f"  📋 Overvej at bruge {best_approach} fremover")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_hybrid_decomposition() 