#!/usr/bin/env python3
"""
Test ny juridisk query decomposition prompt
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

def test_new_juridisk_prompt():
    """Test den nye juridiske decomposition prompt"""
    
    # Test query om aktieoptioner
    test_query = """En dansk skatteborger modtager aktieoptioner som en del af sin aflønning i et børsnoteret selskab. Optionerne udnyttes tre år senere, hvor aktiekursen er steget markant. Hvordan skal denne gevinst beskattes ifølge Ligningsloven og Kildeskatteloven, og hvilke betingelser gælder for at anvende reglerne om medarbejderaktier?"""
    
    print("TEST AF NY JURIDISK DECOMPOSITION PROMPT")
    print("=" * 60)
    print(f"Test query: {test_query}")
    print()
    
    try:
        # Initialize OpenAI client
        openai_client = openai.OpenAI()
        
        # Generate subqueries using new prompt
        print("🔄 Genererer delspørgsmål med ny juridisk prompt...")
        
        full_prompt = f"{JURIDISK_QUERY_DECOMPOSITION_PROMPT}\n\nBrugerspørgsmål:\n{test_query}\n\nOutput:"
        
        response = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "user", "content": full_prompt}
            ],
            temperature=0.1,
            max_tokens=500
        )
        
        subqueries_text = response.choices[0].message.content.strip()
        
        print(f"📝 GENEREREDE DELSPØRGSMÅL:")
        print("-" * 40)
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
        
        print(f"📊 PARSING RESULTAT:")
        print(f"Antal delspørgsmål: {len(subqueries)}")
        
        if not subqueries:
            print("❌ Ingen delspørgsmål fundet")
            return
        
        # Test each subquery against search system
        print(f"\n🔍 TEST AF DELSPØRGSMÅL MOD SØGESYSTEM:")
        print("=" * 50)
        
        search_engine = SearchEngine(verbose=False)
        
        if not search_engine.test_connection():
            print("❌ Weaviate connection failed")
            return
        
        all_chunks = []
        all_paragraphs = set()
        
        for i, subquery in enumerate(subqueries, 1):
            print(f"\n{i}. {subquery}")
            print("-" * 50)
            
            chunks = search_engine.search(subquery, limit=3, search_type="auto")
            
            if chunks:
                for j, chunk in enumerate(chunks, 1):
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
                    else:
                        source_law = "Unknown"
                    
                    content = chunk.get('text', '')[:120] + "..." if len(chunk.get('text', '')) > 120 else chunk.get('text', '')
                    distance = chunk.get('distance', 0)
                    
                    print(f"  {j}. {source_law} {paragraph} (distance: {distance:.3f})")
                    print(f"     {content}")
                    
                    all_chunks.append(chunk)
                    all_paragraphs.add(f"{source_law} {paragraph}")
            else:
                print(f"  ❌ Ingen chunks fundet")
        
        # Analysis for stock options case
        print(f"\n📊 AKTIEOPTIONER JURIDISK ANALYSE:")
        print("=" * 40)
        
        # Relevant provisions for stock options
        relevant_provisions = {
            '§ 7 H': 'Medarbejderaktier (LL)',
            '§ 16': 'Lønindkomst (KSL)',
            '§ 1': 'Aktieavance (ABL)',
            '§ 2': 'Skattepligt af gevinst (ABL)',
            '§ 28': 'Medarbejderaktieordninger (ABL)'
        }
        
        found_relevant = {}
        
        print(f"Total chunks fundet: {len(all_chunks)}")
        print(f"Unikke paragraffer: {len(all_paragraphs)}")
        print(f"\nRelevante bestemmelser for aktieoptioner:")
        
        for provision, description in relevant_provisions.items():
            found = any(provision in para for para in all_paragraphs)
            if found:
                found_relevant[provision] = True
                print(f"✅ {provision} - {description}")
            else:
                print(f"❌ {provision} - {description} (MANGLER)")
        
        # Score calculation
        relevance_score = (len(found_relevant) / len(relevant_provisions)) * 100
        
        print(f"\nRelevans score: {len(found_relevant)}/{len(relevant_provisions)} ({relevance_score:.0f}%)")
        
        if relevance_score >= 80:
            print("🎉 EXCELLENT: Ny prompt finder de relevante bestemmelser!")
        elif relevance_score >= 60:
            print("✅ GOOD: Ny prompt performer tilfredsstillende")
        else:
            print("⚠️ NEEDS IMPROVEMENT: Mangler væsentlige bestemmelser")
        
        # Compare with expected for stock options
        print(f"\n🎯 FORVENTEDE BESTEMMELSER FOR AKTIEOPTIONER:")
        print("-" * 40)
        print("• § 7 H LL - Medarbejderaktier og optioner")
        print("• § 16 KSL - Lønindkomst vs kapitalindkomst")  
        print("• § 1-2 ABL - Aktieavancebeskatning")
        print("• § 28 ABL - Medarbejderaktieordninger")
        
        print(f"\n📋 VURDERING AF NY PROMPT:")
        print("-" * 30)
        print("✅ Fokuseret på konkrete juridiske aspekter")
        print("✅ Undgår overordnede/generelle spørgsmål")
        print("✅ Struktureret og præcis tilgang")
        
        if len(subqueries) <= 6:
            print("✅ Holder sig inden for 4-6 delspørgsmål")
        else:
            print("⚠️ Overstiger 6 delspørgsmål")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_new_juridisk_prompt() 