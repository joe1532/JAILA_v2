#!/usr/bin/env python3
"""
Test ny decomposition prompt - neutral tilgang
"""

import os
import sys
import openai
import re

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.search import SearchEngine

# Den nye decomposition prompt
NEW_DECOMPOSITION_PROMPT = """
Du er en intelligent assistent, der hjælper med at omformulere komplekse faglige spørgsmål til flere mindre, juridisk relevante delspørgsmål. Målet er at gøre hvert delspørgsmål egnet til at finde præcise svar i et juridisk dokumentkorpus vha. en retriever.

**Din opgave er:**

1. Identificér de centrale elementer i hovedspørgsmålet (person, handling, kontekst, ønsket afklaring).
2. Del spørgsmålet op i separate, søgbare delspørgsmål – ét pr. juridisk problemstilling.
3. Brug et klart og neutralt sprog. Ingen lovnavne, paragraffer eller domæneantagelser må nævnes.
4. Sørg for at hvert delspørgsmål kan besvares direkte og specifikt ud fra en enkelt regel eller afgrænset regelsæt.
5. Undgå at gentage oplysninger, lav ikke overlap mellem delspørgsmålene.

**Outputformat:**

1. **Delspørgsmål:** [Formuleret spørgsmål]
   - **Formål:** [Kort forklaring på hvad spørgsmålet afdækker juridisk]
2. …

Giv kun så mange delspørgsmål som nødvendigt for at afdække hele det originale spørgsmål. Du må ikke opfinde ekstra scenarier. Brug kun det input der gives.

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

def test_new_decomposition():
    """Test ny decomposition prompt på begge test cases"""
    
    test_cases = [
        {
            'name': 'Udstationering',
            'query': 'En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?',
            'expected_targets': ['KSL § 1', 'LL § 15P', 'LL § 9E'],
            'expected_description': 'Fuld skattepligt, bundfradrag helårsbolig, udlandsfradrag'
        },
        {
            'name': 'Aktieoptioner', 
            'query': 'En dansk skatteborger modtager aktieoptioner som en del af sin aflønning i et børsnoteret selskab. Optionerne udnyttes tre år senere, hvor aktiekursen er steget markant. Hvordan skal denne gevinst beskattes ifølge Ligningsloven og Kildeskatteloven, og hvilke betingelser gælder for at anvende reglerne om medarbejderaktier?',
            'expected_targets': ['LL § 7P', 'ABL § 1', 'KSL § 1'],
            'expected_description': 'Aktieoptioner beskatning, aktieavance, skattepligt'
        }
    ]
    
    print("TEST AF NY DECOMPOSITION PROMPT")
    print("=" * 60)
    print("Neutral tilgang uden lovnavne/paragraffer")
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
            full_prompt = f"{NEW_DECOMPOSITION_PROMPT}\n\nSpørgsmål:\n{query}"
            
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
            current_subquery = None
            
            for line in lines:
                line = line.strip()
                if line.startswith('**Delspørgsmål:**') or (line.startswith('1.') and '**Delspørgsmål:**' in line):
                    # Extract the question part
                    if '**Delspørgsmål:**' in line:
                        question = line.split('**Delspørgsmål:**')[1].strip()
                        if question.startswith('[') and question.endswith(']'):
                            question = question[1:-1]
                        subqueries.append(question)
                elif re.match(r'^\d+\.\s*\*\*Delspørgsmål:\*\*', line):
                    # Pattern: "2. **Delspørgsmål:** [question]"
                    question = re.sub(r'^\d+\.\s*\*\*Delspørgsmål:\*\*\s*', '', line)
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
        print("📈 SAMMENLIGNING AF NY DECOMPOSITION PROMPT")
        print("=" * 50)
        
        for result in overall_results:
            print(f"\n{result['name']}:")
            print(f"  Delspørgsmål genereret: {result['subqueries_count']}")
            print(f"  Target hit rate: {result['hit_rate']:.0f}%")
            print(f"  Fundet paragraffer: {len(result['found_paragraphs'])}")
        
        # Compare with previous results
        print(f"\n🔄 SAMMENLIGNING MED TIDLIGERE METODER:")
        print("-" * 40)
        
        # Udstationering
        udst_result = next(r for r in overall_results if r['name'] == 'Udstationering')
        print(f"Udstationering:")
        print(f"  Hybrid metode: 50% relevance") 
        print(f"  Juridisk prompt: 83% overall")
        print(f"  Ny neutral prompt: {udst_result['hit_rate']:.0f}% hit rate")
        
        # Aktieoptioner
        aktie_result = next(r for r in overall_results if r['name'] == 'Aktieoptioner')
        print(f"\nAktieoptioner:")
        print(f"  Før fix: 0% (formatting)")
        print(f"  Efter fix: 36% hit rate")
        print(f"  Ny neutral prompt: {aktie_result['hit_rate']:.0f}% hit rate")
        
        # Assessment
        avg_hit_rate = sum(r['hit_rate'] for r in overall_results) / len(overall_results)
        
        print(f"\nGennmsnitlig performance: {avg_hit_rate:.0f}%")
        
        if avg_hit_rate >= 70:
            print("🎉 EXCELLENT: Ny prompt performer meget godt!")
        elif avg_hit_rate >= 50:
            print("✅ GOOD: Tilfredsstillende performance")
        else:
            print("⚠️ MODERATE: Kan forbedres")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_new_decomposition() 