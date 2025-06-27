#!/usr/bin/env python3
"""
Kompakt test af ny juridisk prompt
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

def test_compact():
    """Kompakt test af ny prompt"""
    
    test_query = """En dansk skatteborger modtager aktieoptioner som en del af sin aflønning i et børsnoteret selskab. Optionerne udnyttes tre år senere, hvor aktiekursen er steget markant. Hvordan skal denne gevinst beskattes ifølge Ligningsloven og Kildeskatteloven, og hvilke betingelser gælder for at anvende reglerne om medarbejderaktier?"""
    
    print("KOMPAKT TEST AF NY JURIDISK PROMPT")
    print("=" * 50)
    
    try:
        # Generate subqueries
        openai_client = openai.OpenAI()
        
        full_prompt = f"{JURIDISK_QUERY_DECOMPOSITION_PROMPT}\n\nBrugerspørgsmål:\n{test_query}\n\nOutput:"
        
        response = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": full_prompt}],
            temperature=0.1,
            max_tokens=500
        )
        
        subqueries_text = response.choices[0].message.content.strip()
        
        print("📝 GENEREREDE DELSPØRGSMÅL:")
        print(subqueries_text)
        print()
        
        # Parse and search
        subqueries = []
        for line in subqueries_text.split('\n'):
            line = line.strip()
            if line.startswith('-') or line.startswith('•'):
                subquery = line[1:].strip()
                if subquery:
                    subqueries.append(subquery)
        
        print(f"🔍 CHUNKS FUNDET:")
        search_engine = SearchEngine(verbose=False)
        
        all_paragraphs = set()
        
        for i, subquery in enumerate(subqueries, 1):
            chunks = search_engine.search(subquery, limit=2, search_type="auto")
            
            for chunk in chunks:
                paragraph = chunk.get('paragraph', 'N/A')
                law_number = chunk.get('law_number', 'N/A')
                
                if 'LBK nr. 55' in law_number:
                    source_law = "KSL"
                elif 'LBK nr. 42' in law_number:
                    source_law = "LL"
                elif 'LBK nr. 172' in law_number:
                    source_law = "ABL"
                else:
                    source_law = "Unknown"
                
                all_paragraphs.add(f"{source_law} {paragraph}")
        
        print(f"Unikke paragraffer fundet: {len(all_paragraphs)}")
        for para in sorted(all_paragraphs):
            print(f"  • {para}")
        
        # Check relevance for stock options
        relevant_provisions = {
            '§ 7 H': 'Medarbejderaktier (LL)',
            '§ 7 P': 'Aktieoptioner (LL)', 
            '§ 16': 'Lønindkomst (KSL)',
            '§ 1': 'Aktieavance (ABL)',
            '§ 28': 'Medarbejderaktieordninger (ABL)'
        }
        
        print(f"\n📊 RELEVANS ANALYSE:")
        found = 0
        
        for provision, description in relevant_provisions.items():
            if any(provision in para for para in all_paragraphs):
                print(f"✅ {provision} - {description}")
                found += 1
            else:
                print(f"❌ {provision} - {description}")
        
        score = (found / len(relevant_provisions)) * 100
        print(f"\nScore: {found}/{len(relevant_provisions)} ({score:.0f}%)")
        
        # Key finding
        if '§ 7 P' in str(all_paragraphs):
            print("🎯 FINDER § 7 P (aktieoptioner) - KORREKT!")
        else:
            print("⚠️ Mangler § 7 P (aktieoptioner)")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_compact() 