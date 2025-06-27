#!/usr/bin/env python3
"""
Test ny juridisk prompt på det originale udstationeringsspørgsmål
"""

import os
import sys
import openai

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.search import SearchEngine

# Den nye juridiske prompt
JURIDISK_QUERY_DECOMPOSITION_PROMPT = """
Du er en juridisk assistent, der arbejder med at omskrive juridiske forespørgsler til strukturerede, præcise delspørgsmål, som kan anvendes til dokumenthentning i et Retrieval-Augmented Generation (RAG) system.

Opgave:
Du modtager komplekse juridiske spørgsmål stillet af brugere. Dit mål er at opdele dem i relevante delspørgsmål, som hver især:

1. er fokuserede på ét juridisk aspekt
2. kan relateres til én eller få bestemmelser i lovgivningen
3. er præcise og fri for gentagelser
4. er anvendelige til søgning i lovtekster, afgørelser eller bemærkninger

Retningslinjer:
- Brug ikke hypotetiske eksempler ud over brugerens fakta
- Undgå at gentage information eller formulere overlappende spørgsmål
- Inkludér ikke overordnede opsamlende spørgsmål
- Stil kun delspørgsmål, der realistisk kan besvares med lovgivning eller kendt praksis
- Hvis relevante, må du medtage max. 4-6 delspørgsmål

Outputformat:
Returnér delspørgsmålene i en punktopstillet liste uden forklaringer eller noter.

Eksempel:
Brugerspørgsmål:
"En person arbejder midlertidigt i udlandet og udlejer sin bolig. Hvordan beskattes løn og lejeindtægter?"

Output:
- Hvordan defineres skattepligt for en person med bopæl i hjemlandet men arbejde i udlandet?
- Hvordan beskattes lejeindtægter fra midlertidig udlejning af helårsbolig?
- Findes der bundfradrag eller andre lempelser ved udlejning i denne situation?

Brug dette format ved alle kommende opgaver.
"""

def test_udstationering():
    """Test ny prompt på udstationeringsspørgsmål"""
    
    # Det originale spørgsmål
    original_query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    print("TEST NY PROMPT PÅ UDSTATIONERINGSSPØRGSMÅL")
    print("=" * 55)
    
    try:
        # Generate subqueries with new prompt
        openai_client = openai.OpenAI()
        
        full_prompt = f"{JURIDISK_QUERY_DECOMPOSITION_PROMPT}\n\nBrugerspørgsmål:\n{original_query}\n\nOutput:"
        
        response = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": full_prompt}],
            temperature=0.1,
            max_tokens=500
        )
        
        subqueries_text = response.choices[0].message.content.strip()
        
        print("📝 NY PROMPT DELSPØRGSMÅL:")
        print(subqueries_text)
        print()
        
        # Parse subqueries
        subqueries = []
        for line in subqueries_text.split('\n'):
            line = line.strip()
            if line.startswith('-') or line.startswith('•'):
                subquery = line[1:].strip()
                if subquery:
                    subqueries.append(subquery)
        
        # Search for chunks
        search_engine = SearchEngine(verbose=False)
        all_paragraphs = set()
        
        print(f"🔍 CHUNKS FUNDET PER DELSPØRGSMÅL:")
        
        for i, subquery in enumerate(subqueries, 1):
            print(f"\n{i}. {subquery}")
            chunks = search_engine.search(subquery, limit=2, search_type="auto")
            
            for chunk in chunks:
                paragraph = chunk.get('paragraph', 'N/A')
                law_number = chunk.get('law_number', 'N/A')
                
                if 'LBK nr. 55' in law_number:
                    source_law = "KSL"
                elif 'LBK nr. 42' in law_number:
                    source_law = "LL"
                else:
                    source_law = "Unknown"
                
                content = chunk.get('text', '')[:80] + "..." if len(chunk.get('text', '')) > 80 else chunk.get('text', '')
                
                print(f"   • {source_law} {paragraph}: {content}")
                all_paragraphs.add(f"{source_law} {paragraph}")
        
        print(f"\n📊 SAMMENLIGNING MED KORREKTE BESTEMMELSER:")
        print("-" * 45)
        
        # Korrekte bestemmelser for udstationeringssagen
        correct_provisions = {
            '§ 1': 'Fuld skattepligt (bopæl Danmark) - KSL',
            '§ 15 P': 'Bundfradrag helårsbolig - LL',
            '§ 9 E': 'Udlandsfradrag - LL'
        }
        
        # Irrelevante bestemmelser
        irrelevant_provisions = {
            '§ 2': 'Begrænset skattepligt (irrelevant)',
            '§ 15 A': 'Lejeværdi egen bolig (irrelevant)',
            '§ 15 O': 'Bundfradrag fritidsbolig (vildledende)'
        }
        
        print(f"✅ KORREKTE BESTEMMELSER:")
        correct_found = 0
        for provision, description in correct_provisions.items():
            if any(provision in para for para in all_paragraphs):
                print(f"  ✅ {provision} - {description}")
                correct_found += 1
            else:
                print(f"  ❌ {provision} - {description}")
        
        print(f"\n❌ IRRELEVANTE BESTEMMELSER:")
        irrelevant_found = 0
        for provision, description in irrelevant_provisions.items():
            if any(provision in para for para in all_paragraphs):
                print(f"  ⚠️ {provision} - {description} (FUNDET)")
                irrelevant_found += 1
            else:
                print(f"  ✅ {provision} - {description} (IKKE FUNDET)")
        
        # Scoring
        relevance_score = (correct_found / len(correct_provisions)) * 100
        precision_score = ((len(irrelevant_provisions) - irrelevant_found) / len(irrelevant_provisions)) * 100
        overall_score = (relevance_score + precision_score) / 2
        
        print(f"\n🎯 PERFORMANCE SCORES:")
        print(f"Relevance (korrekte fundet): {correct_found}/{len(correct_provisions)} ({relevance_score:.0f}%)")
        print(f"Precision (undgår irrelevante): {len(irrelevant_provisions) - irrelevant_found}/{len(irrelevant_provisions)} ({precision_score:.0f}%)")
        print(f"Overall score: {overall_score:.0f}%")
        
        # Comparison with hybrid method
        print(f"\n📈 SAMMENLIGNING MED HYBRID METODEN:")
        print(f"Hybrid metode: 50% relevance (fandt § 1, § 9 E, men også § 2, § 15 A)")
        print(f"Ny prompt: {overall_score:.0f}% overall")
        
        if overall_score > 50:
            print("🎉 NY PROMPT ER BEDRE end hybrid metoden!")
        else:
            print("⚠️ Ny prompt performer ikke bedre end hybrid")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_udstationering() 