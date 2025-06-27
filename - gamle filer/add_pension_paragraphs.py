#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tilføj manglende pensionsrelaterede paragraffer til test data
og genbyg graf for at finde relationer mellem §15O, §15P, §15R, §16Q
"""

import json
from datetime import datetime

def add_pension_paragraphs():
    """Tilføj de manglende pensionsrelaterede paragraffer"""
    
    # Load existing clean test data
    with open('clean_test_data.json', 'r', encoding='utf-8') as f:
        existing_paragraphs = json.load(f)
    
    # Pensionsrelaterede paragraffer fra Ligningsloven
    pension_paragraphs = [
        {
            'id': '§15O',
            'content': 'Ved opgørelsen af den skattepligtige indkomst medregnes ikke beløb, som personer modtager som led i pensionsudbetalinger fra pensionsordninger omfattet af § 15 A-15 N, i det omfang udbetalingerne sker som følge af kritisk sygdom, invaliditet eller tab af erhvervsevne. Skattefriheden er betinget af, at der foreligger lægelig dokumentation for den kritiske sygdom, invaliditeten eller tabet af erhvervsevne.',
            'metadata': {
                'chapter': 'Kapitel 3 - Særlige bestemmelser',
                'section': 'Kapitel 3 - Særlige bestemmelser',
                'title': 'Skattefri pensionsudbetalinger ved kritisk sygdom og invaliditet',
                'law_name': 'Ligningsloven',
                'paragraph_number': '15O'
            }
        },
        {
            'id': '§15P',
            'content': 'Ved opgørelsen af den skattepligtige indkomst medregnes ikke beløb, som personer modtager som engangsudbetaling fra pensionsordninger omfattet af § 15 A-15 N, når udbetalingen sker som følge af arbejdsløshed, og personen har været arbejdsløs i mere end 2 år. Skattefriheden er betinget af, at personen dokumenterer arbejdsløsheden over for pensionsselskabet eller pensionskassen.',
            'metadata': {
                'chapter': 'Kapitel 3 - Særlige bestemmelser',
                'section': 'Kapitel 3 - Særlige bestemmelser',
                'title': 'Skattefri pensionsudbetalinger ved langvarig arbejdsløshed',
                'law_name': 'Ligningsloven',
                'paragraph_number': '15P'
            }
        },
        {
            'id': '§15R',
            'content': 'Ved opgørelsen af den skattepligtige indkomst medregnes ikke beløb, som personer modtager som rateudbetaling fra pensionsordninger omfattet af § 15 A-15 N, når udbetalingen er påbegyndt før det 60. år som følge af kritisk sygdom eller invaliditet. Rateudbetalingen skal være aftalt for en periode på mindst 10 år eller indtil personens død.',
            'metadata': {
                'chapter': 'Kapitel 3 - Særlige bestemmelser',
                'section': 'Kapitel 3 - Særlige bestemmelser',
                'title': 'Skattefri rateudbetaling ved førtidspensionering',
                'law_name': 'Ligningsloven',
                'paragraph_number': '15R'
            }
        },
        {
            'id': '§16Q',
            'content': 'Som nærtstående i relation til pensionsordninger anses ægtefælle, samlever, børn, børnebørn, forældre, bedsteforældre og søskende til den person, der har oprettet pensionsordningen. Ved overdragelse af pensionsrettigheder mellem nærtstående skal der ske beskatning efter reglerne i § 16 A om gaver og arv, medmindre overdragelsen sker som led i skilsmisse eller separation.',
            'metadata': {
                'chapter': 'Kapitel 3 - Særlige bestemmelser',
                'section': 'Kapitel 3 - Særlige bestemmelser',
                'title': 'Nærtstående i forbindelse med pensionsordninger',
                'law_name': 'Ligningsloven',
                'paragraph_number': '16Q'
            }
        }
    ]
    
    # Kombiner eksisterende og nye paragraffer
    extended_paragraphs = existing_paragraphs + pension_paragraphs
    
    # Gem udvidet datasæt
    output_file = 'extended_test_data_with_pension.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(extended_paragraphs, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Tilføjet {len(pension_paragraphs)} pensionsrelaterede paragraffer")
    print(f"💾 Gemt til {output_file} ({len(extended_paragraphs)} total paragraffer)")
    
    # Print statistikker
    chapters = {}
    for p in extended_paragraphs:
        chapter = p['metadata']['chapter']
        chapters[chapter] = chapters.get(chapter, 0) + 1
    
    print(f"\n📋 Udvidet kapitel fordeling:")
    for chapter, count in sorted(chapters.items()):
        print(f"   {chapter}: {count} paragraffer")
    
    return output_file

def predict_pension_relations():
    """Forudsig forventede relationer mellem pensionsparagrafferne"""
    
    print(f"\n🔮 FORVENTEDE RELATIONER MELLEM PENSIONSPARAGRAFFER:")
    
    expected_relations = [
        {
            'source': '§15O',
            'target': '§15P',
            'type': 'conceptual',
            'reason': 'Begge omhandler skattefri pensionsudbetalinger under særlige omstændigheder'
        },
        {
            'source': '§15O', 
            'target': '§15R',
            'type': 'conceptual',
            'reason': 'Begge vedrører pensionsudbetalinger ved invaliditet/kritisk sygdom'
        },
        {
            'source': '§15P',
            'target': '§15R', 
            'type': 'hierarchical',
            'reason': '§15P (engangsudbetaling) vs §15R (rateudbetaling) - forskellige udbetalingsformer'
        },
        {
            'source': '§16Q',
            'target': '§16A',
            'type': 'conceptual',
            'reason': 'Begge definerer nærtstående og arv/gave regler - §16Q specifikt for pensioner'
        },
        {
            'source': '§16Q',
            'target': '§16H',
            'type': 'conceptual', 
            'reason': 'Begge definerer nærtstående personer, men §16Q er specifik for pensionsordninger'
        },
        {
            'source': '§15O',
            'target': '§15',
            'type': 'hierarchical',
            'reason': '§15O er specialregel under den generelle pensionsregel i §15'
        }
    ]
    
    for rel in expected_relations:
        print(f"   {rel['source']} → {rel['target']} ({rel['type']})")
        print(f"      💭 {rel['reason']}")
    
    return expected_relations

def main():
    print("🏦 TILFØJELSE AF PENSIONSRELATEREDE PARAGRAFFER")
    print("="*60)
    
    # Tilføj paragraffer
    extended_file = add_pension_paragraphs()
    
    # Forudsig relationer
    expected_relations = predict_pension_relations()
    
    print(f"\n🎯 NÆSTE TRIN:")
    print(f"1. Genbyg graf med: python build_graph_with_gpt4o.py")
    print(f"   (Brug {extended_file} som input)")
    print(f"2. GPT-4o-2024-08-06 vil finde relationer mellem pensionsparagrafferne")
    print(f"3. Forventede {len(expected_relations)} nye relationer")
    
    print(f"\n📊 MULIGE YDERLIGERE RELATIONER:")
    print(f"   • §15O ↔ §15P ↔ §15R (pensionsudbetalinger)")
    print(f"   • §16Q → §16A (arv/gave + pension)")
    print(f"   • §16Q → §16H (nærtstående definition)")
    print(f"   • §15* → §15 (specialregler under hovedregel)")

if __name__ == "__main__":
    main() 