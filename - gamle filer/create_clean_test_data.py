#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Skab ren test data til Graph Retriever systemet 
Bruger GPT-4o-2024-08-06 som specificeret
"""

import json
import re
from typing import List, Dict, Any

def create_clean_test_sample() -> List[Dict[str, Any]]:
    """
    Skab et mindre, men rent sample datasæt til test af graph retriever
    Baseret på de vigtigste paragraffer fra Ligningsloven
    """
    
    # Håndcurated sample af vigtige ligningslov paragraffer
    test_paragraphs = [
        {
            'id': '§1',
            'content': 'Ved påligningen af indkomstskat til staten anvendes reglerne i lov nr. 149 af 10. april 1922 om indkomstskat til staten med de ændringer og tilføjelser, der fastsættes i denne lov.',
            'metadata': {
                'chapter': 'Kapitel 1 - Skattepligt og grundlæggende regler',
                'section': 'Kapitel 1 - Skattepligt og grundlæggende regler',
                'title': 'Påligningen af indkomstskat til staten',
                'law_name': 'Ligningsloven',
                'paragraph_number': '1'
            }
        },
        {
            'id': '§2',
            'content': 'Skattepligtige, 1) hvorover fysiske eller juridiske personer udøver en bestemmende indflydelse, 2) der udøver en bestemmende indflydelse over juridiske personer, 3) der er koncernforbundet med en juridisk person, 4) der har et fast driftssted beliggende i udlandet, 5) der er en udenlandsk fysisk eller juridisk person med et fast driftssted i Danmark, eller 6) der er en udenlandsk fysisk eller juridisk person med kulbrintetilknyttet virksomhed omfattet af kulbrinteskattelovens § 21, stk. 1 eller 4, skal ved opgørelsen af den skatte- eller udlodningspligtige indkomst anvende priser og vilkår for handelsmæssige eller økonomiske transaktioner med ovennævnte parter i nr. 1-6 (kontrollerede transaktioner) i overensstemmelse med, hvad der kunne være opnået, hvis transaktionerne var afsluttet mellem uafhængige parter.',
            'metadata': {
                'chapter': 'Kapitel 1 - Skattepligt og grundlæggende regler',
                'section': 'Kapitel 1 - Skattepligt og grundlæggende regler',
                'title': 'Kontrollerede transaktioner og transfer pricing',
                'law_name': 'Ligningsloven',
                'paragraph_number': '2'
            }
        },
        {
            'id': '§3',
            'content': 'Skattepligtige selskaber og foreninger m.v. skal ved indkomstopgørelsen og skatteberegningen se bort fra arrangementer eller serier af arrangementer, der er tilrettelagt med det hovedformål, eller der som et af hovedformålene har at opnå en skattefordel, som virker mod formålet og hensigten med skatteretten, og som ikke er reelt under hensyntagen til alle relevante faktiske forhold og omstændigheder.',
            'metadata': {
                'chapter': 'Kapitel 1 - Skattepligt og grundlæggende regler',
                'section': 'Kapitel 1 - Skattepligt og grundlæggende regler',
                'title': 'Generel anti-omgåelsesregel (GAAR)',
                'law_name': 'Ligningsloven',
                'paragraph_number': '3'
            }
        },
        {
            'id': '§5',
            'content': 'Renteudgifter fradrages ved opgørelsen af den skattepligtige indkomst i det indkomstår, hvori renten forfalder til betaling, jf. dog stk. 2, 5, 6, 7 og 8. Det samme gælder for udgifter til løbende provisioner eller præmier for lån, som den skattepligtige optager, og for præmier og lignende løbende ydelser for kaution for den skattepligtiges gæld.',
            'metadata': {
                'chapter': 'Kapitel 2 - Indkomstopgørelse og fradrag',
                'section': 'Kapitel 2 - Indkomstopgørelse og fradrag',
                'title': 'Renteudgifter og tidspunktet for fradrag',
                'law_name': 'Ligningsloven',
                'paragraph_number': '5'
            }
        },
        {
            'id': '§7',
            'content': 'Til den skattepligtige indkomst medregnes ikke: 1) Gaver, der hidrører fra indsamlede bidrag, forudsat at gaven alene har karakter af en anerkendelse af modtagerens fortjenester eller er ydet i anledning af modtagerens alvorlige sygdom eller tilskadekomst eller er ydet til personer, der har været udsat for en ulykke, forbrydelse eller katastrofe, eller til disses efterladte.',
            'metadata': {
                'chapter': 'Kapitel 2 - Indkomstopgørelse og fradrag',
                'section': 'Kapitel 2 - Indkomstopgørelse og fradrag',
                'title': 'Skattefri gaver og ydelser',
                'law_name': 'Ligningsloven',
                'paragraph_number': '7'
            }
        },
        {
            'id': '§8',
            'content': 'Ved opgørelsen af den skattepligtige indkomst kan fradrages: Renter af gæld samt løbende provisioner eller præmier for lån og kautioner. Præmier og lignende løbende ydelser for kaution for den skattepligtiges gæld. Bortset fra de i stk. 2 nævnte tilfælde kan ikke fradrages renter af gæld og lignende løbende ydelser, som påhviler fast ejendom, der ikke er omfattet af ejendomsværdiskatteloven.',
            'metadata': {
                'chapter': 'Kapitel 2 - Indkomstopgørelse og fradrag',
                'section': 'Kapitel 2 - Indkomstopgørelse og fradrag',
                'title': 'Fradragsberettigede renteudgifter',
                'law_name': 'Ligningsloven',
                'paragraph_number': '8'
            }
        },
        {
            'id': '§15',
            'content': 'Til den skattepligtige indkomst medregnes ikke pensioner, ventepenge, kappegaver og andre lignende ydelser, som udbetales fra forsikringsselskaber, pensionskasser, pensionsfonde og lignende institutioner, i det omfang disse ydelser hidrører fra arbejdsgiverbidrag eller fra egne bidrag, der ved opgørelsen af den skattepligtige indkomst er fradraget efter § 14.',
            'metadata': {
                'chapter': 'Kapitel 3 - Særlige bestemmelser',
                'section': 'Kapitel 3 - Særlige bestemmelser',
                'title': 'Pensionsudbetalinger og skatteregler',
                'law_name': 'Ligningsloven',
                'paragraph_number': '15'
            }
        },
        {
            'id': '§16A',
            'content': 'Ved opgørelsen af den skattepligtige indkomst medregnes ikke gaver, som personer eller dødsboer modtager én gang for alle ved testamentariske dispositioner, ved gaver i levende live eller ved arv. Er der ydet en gave eller arv, der helt eller delvis består af en fordring på giveren, henholdsvis arveladeren, beskattes den hos modtageren efter skattelovgivningens almindelige regler.',
            'metadata': {
                'chapter': 'Kapitel 3 - Særlige bestemmelser',
                'section': 'Kapitel 3 - Særlige bestemmelser',
                'title': 'Arv og gaver - skattefriheden',
                'law_name': 'Ligningsloven',
                'paragraph_number': '16A'
            }
        },
        {
            'id': '§16H',
            'content': 'Som nærtstående til en fysisk person anses dennes ægtefælle, forældre og bedsteforældre samt børn og børnebørn og disses ægtefæller eller dødsboer efter de nævnte personer. Stedbarns- og adoptivforhold sidestilles med oprindeligt slægtskabsforhold. Som nærtstående til en juridisk person anses fysiske personer eller juridiske personer, der har en væsentlig indflydelse på den juridiske person.',
            'metadata': {
                'chapter': 'Kapitel 3 - Særlige bestemmelser',
                'section': 'Kapitel 3 - Særlige bestemmelser',
                'title': 'Definition af nærtstående personer',
                'law_name': 'Ligningsloven',
                'paragraph_number': '16H'
            }
        },
        {
            'id': '§27',
            'content': 'Told- og skatteforvaltningen kan ændre ansættelser af skatter, når forholdene taler derfor, og adgangen til at foretage ansættelsen ikke er forældet efter skatteforvaltningslovens § 26.',
            'metadata': {
                'chapter': 'Kapitel 4 - Administration og kontrol',
                'section': 'Kapitel 4 - Administration og kontrol',
                'title': 'Skatteforvaltningens adgang til ændring af ansættelser',
                'law_name': 'Ligningsloven',
                'paragraph_number': '27'
            }
        }
    ]
    
    return test_paragraphs

def validate_test_data(paragraphs: List[Dict[str, Any]]) -> bool:
    """
    Validér at test data er i korrekt format til GPT-4o-2024-08-06
    """
    
    required_fields = ['id', 'content', 'metadata']
    required_metadata = ['chapter', 'section', 'title', 'law_name', 'paragraph_number']
    
    for i, para in enumerate(paragraphs):
        # Check main fields
        for field in required_fields:
            if field not in para:
                print(f"❌ Paragraf {i}: Mangler field '{field}'")
                return False
        
        # Check metadata fields
        for field in required_metadata:
            if field not in para['metadata']:
                print(f"❌ Paragraf {i}: Mangler metadata field '{field}'")
                return False
        
        # Validate ID format
        if not re.match(r'^§\d+[A-Z]*$', para['id']):
            print(f"❌ Paragraf {i}: Ugyldigt ID format '{para['id']}'")
            return False
            
        # Check content length
        if len(para['content']) < 20:
            print(f"❌ Paragraf {i}: Content for kort ({len(para['content'])} tegn)")
            return False
    
    print("✅ Alle test paragraffer har korrekt format")
    return True

def print_test_statistics(paragraphs: List[Dict[str, Any]]):
    """Print statistikker om test datasæt"""
    
    print(f"\n📊 TEST DATASÆT STATISTIKKER:")
    print(f"   Total paragraffer: {len(paragraphs)}")
    
    # Chapter distribution
    chapters = {}
    for p in paragraphs:
        chapter = p['metadata']['chapter']
        chapters[chapter] = chapters.get(chapter, 0) + 1
    
    print(f"\n📋 Kapitel fordeling:")
    for chapter, count in sorted(chapters.items()):
        print(f"   {chapter}: {count} paragraffer")
    
    # Content lengths
    lengths = [len(p['content']) for p in paragraphs]
    avg_length = sum(lengths) / len(lengths) if lengths else 0
    
    print(f"\n📝 Indhold statistikker:")
    print(f"   Gennemsnitlig længde: {avg_length:.0f} tegn")
    print(f"   Korteste: {min(lengths)} tegn")
    print(f"   Længste: {max(lengths)} tegn")
    
    # Estimated cost for GPT-4o-2024-08-06
    total_chars = sum(lengths)
    estimated_tokens = total_chars / 3.5  # Rough estimate for Danish
    cost_per_1k_tokens = 0.0025  # GPT-4o cost
    estimated_cost = (estimated_tokens / 1000) * cost_per_1k_tokens
    
    print(f"\n💰 Cost estimation (GPT-4o-2024-08-06):")
    print(f"   Estimated tokens: {estimated_tokens:.0f}")
    print(f"   Estimated cost: ${estimated_cost:.4f} USD")

def main():
    print("🔬 SKABELSE AF CLEAN TEST DATA TIL GRAPH RETRIEVER")
    print("="*60)
    print("Model: GPT-4o-2024-08-06")
    print("Format: JSON med korrekt struktur")
    
    # Create clean test data
    test_paragraphs = create_clean_test_sample()
    
    # Validate format
    if validate_test_data(test_paragraphs):
        # Save to JSON
        output_file = "clean_test_data.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(test_paragraphs, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 Gemt clean test data til {output_file}")
        
        # Print statistics
        print_test_statistics(test_paragraphs)
        
        # Create sample paragraph for demo
        sample_paragraph = test_paragraphs[0]
        print(f"\n📄 EKSEMPEL PARAGRAF FORMAT:")
        print(json.dumps(sample_paragraph, ensure_ascii=False, indent=2))
        
        print(f"\n🎯 KLAR TIL GRAPH RETRIEVER TEST!")
        print(f"   ✅ Format valideret for GPT-4o-2024-08-06")
        print(f"   ✅ {len(test_paragraphs)} paragraffer klar")
        print(f"   ✅ Clean ID format (§1, §2, §16A, etc.)")
        print(f"   ✅ Korrekt metadata struktur")
        print(f"   ✅ Realistic indhold til relation extraction")
        
        print(f"\n📋 NÆSTE TRIN:")
        print(f"   1. Load {output_file} i graph retriever")
        print(f"   2. Test batch creation and LLM integration")
        print(f"   3. Verificer relation extraction kvalitet")
        
    else:
        print("❌ Validation fejlede")

if __name__ == "__main__":
    main() 