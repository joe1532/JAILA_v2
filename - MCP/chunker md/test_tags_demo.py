#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for adaptive legal tags functionality
Demonstrerer 1-7 tags baseret på tekstlængde
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp_chunker import (
    extract_legal_tags,
    _extract_legal_tags_fallback,
    _validate_and_clean_tags,
    _categorize_tags,
    ChunkerConfig,
    RobustFallbackHandler
)

def test_adaptive_tags():
    """Test adaptive tag extraction baseret på tekstlængde"""
    
    # Test cases med forskellige tekstlængder
    test_cases = [
        {
            "name": "Meget kort tekst (< 200 tegn)",
            "text": "§ 33A. Skattepligt ved flytning til udlandet.",
            "expected_tags": "1-2"
        },
        {
            "name": "Kort tekst (200-500 tegn)",
            "text": """§ 33A. Personer, der er fuldt skattepligtige efter § 1, kan ved flytning til udlandet få nedsat eller ophævet skattepligten efter reglerne i stk. 2-4. Dette kræver dog, at personen opfylder betingelserne for udlandslempelse efter dobbeltbeskatningsaftaler.""",
            "expected_tags": "2-3"
        },
        {
            "name": "Medium tekst (500-1000 tegn)",
            "text": """§ 33A. Udlandslempelse ved flytning

Stk. 1. Personer, der er fuldt skattepligtige efter § 1, kan ved flytning til udlandet få nedsat eller ophævet skattepligten efter reglerne i stk. 2-4. Dette kræver dog, at personen opfylder betingelserne for udlandslempelse efter dobbeltbeskatningsaftaler.

Stk. 2. Udlandslempelse gives kun, hvis personen har bopæl i det nye land og er skattepligtig der. Opholdskravet er 183 dage inden for et kalenderår.""",
            "expected_tags": "3-4"
        },
        {
            "name": "Lang tekst (1000-1500 tegn)",
            "text": """§ 33A. Udlandslempelse ved flytning til udlandet

Stk. 1. Personer, der er fuldt skattepligtige efter § 1, kan ved flytning til udlandet få nedsat eller ophævet skattepligten efter reglerne i stk. 2-4. Dette kræver dog, at personen opfylder betingelserne for udlandslempelse efter dobbeltbeskatningsaftaler.

Stk. 2. Udlandslempelse gives kun, hvis personen har bopæl i det nye land og er skattepligtig der. Opholdskravet er 183 dage inden for et kalenderår. Personen skal kunne dokumentere sin skattepligtige status i det nye land.

Stk. 3. Ved flytning til EU-lande gælder særlige regler for personer med aktieindkomst og kapitalindkomst. Creditlempelse anvendes for indkomst fra danske kilder.""",
            "expected_tags": "4-5"
        },
        {
            "name": "Meget lang tekst (> 1500 tegn)",
            "text": """§ 33A. Udlandslempelse ved flytning til udlandet

Stk. 1. Personer, der er fuldt skattepligtige efter § 1, kan ved flytning til udlandet få nedsat eller ophævet skattepligten efter reglerne i stk. 2-4. Dette kræver dog, at personen opfylder betingelserne for udlandslempelse efter dobbeltbeskatningsaftaler.

Stk. 2. Udlandslempelse gives kun, hvis personen har bopæl i det nye land og er skattepligtig der. Opholdskravet er 183 dage inden for et kalenderår. Personen skal kunne dokumentere sin skattepligtige status i det nye land gennem officielle dokumenter.

Stk. 3. Ved flytning til EU-lande gælder særlige regler for personer med aktieindkomst og kapitalindkomst. Creditlempelse anvendes for indkomst fra danske kilder, mens eksemptionslempelse kan anvendes for erhvervsindkomst.

Stk. 4. Ansættelse af udlandslempelse kan genoptages inden for 3 år efter udløbet af det indkomstår, hvor flytningen fandt sted. Klage over skatteansættelsen kan indgives til Skatteankenævnet inden for 3 måneder. Ved væsentlige ændringer i den skattepligtige status kan genoptagelse ske uden tidsbegrænsning.""",
            "expected_tags": "5-7"
        }
    ]
    
    print("=== TEST AF ADAPTIVE TAGS BASERET PÅ TEKSTLÆNGDE ===\n")
    
    # Test med fallback (regelbaseret)
    print("🔄 REGELBASERET FALLBACK TEST:")
    print("-" * 50)
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{i}. {test_case['name']}")
        print(f"   Tekstlængde: {len(test_case['text'])} tegn")
        print(f"   Forventet tags: {test_case['expected_tags']}")
        
        # Test fallback
        result = _extract_legal_tags_fallback(test_case['text'])
        
        print(f"   Faktiske tags: {len(result['tags'])} tags")
        print(f"   Tags: {result['tags']}")
        print(f"   Target count: {result.get('target_tag_count', 'N/A')}")
        print(f"   Extraction method: {result.get('extraction_method', 'N/A')}")
        
        # Vis kategoriserede tags
        categorized = result.get('categorized_tags', {})
        if categorized:
            print(f"   Kategorier:")
            for category, tags in categorized.items():
                if tags:
                    print(f"     - {category}: {tags}")
    
    # Test med OpenAI (hvis API key er tilgængelig)
    print("\n\n🤖 OPENAI GPT-4o TEST:")
    print("-" * 50)
    
    try:
        config = ChunkerConfig()
        fallback_handler = RobustFallbackHandler(config)
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n{i}. {test_case['name']}")
            print(f"   Tekstlængde: {len(test_case['text'])} tegn")
            print(f"   Forventet tags: {test_case['expected_tags']}")
            
            # Test med OpenAI
            result = extract_legal_tags(test_case['text'], fallback_handler)
            
            print(f"   Faktiske tags: {len(result['tags'])} tags")
            print(f"   Tags: {result['tags']}")
            print(f"   Target count: {result.get('target_tag_count', 'N/A')}")
            print(f"   Extraction method: {result.get('extraction_method', 'N/A')}")
            print(f"   Confidence: {result.get('tag_confidence', 'N/A')}")
            
            # Vis kategoriserede tags
            categorized = result.get('categorized_tags', {})
            if categorized:
                print(f"   Kategorier:")
                for category, tags in categorized.items():
                    if tags:
                        print(f"     - {category}: {tags}")
    
    except Exception as e:
        print(f"   ❌ OpenAI test fejlede: {e}")
        print("   💡 Sørg for at OPENAI_API_KEY er sat som miljøvariabel")
        print("   💡 Installer OpenAI: pip install openai")

def test_tag_quality():
    """Test tag kvalitet og validering"""
    print("\n\n=== TEST AF TAG KVALITET OG VALIDERING ===\n")
    
    # Test cases med forskellige kvaliteter
    test_tags = [
        {
            "name": "Gode juridiske tags",
            "tags": ["udlandslempelse", "dobbeltbeskatning", "bopæl", "skattepligt"],
            "text": "§ 33A handler om udlandslempelse ved dobbeltbeskatning for personer med bopæl i udlandet og skattepligt i Danmark"
        },
        {
            "name": "Blandede tags (gode og dårlige)",
            "tags": ["fradrag", "regler", "bestemmelser", "indkomstskat", "skat"],
            "text": "Reglerne om fradrag i indkomstskat er fastsat i bestemmelser om skat"
        },
        {
            "name": "Dårlige generelle tags",
            "tags": ["lovgivning", "paragraf", "tekst", "information"],
            "text": "Denne lovgivning indeholder paragraffer med tekst og information"
        }
    ]
    
    for i, test_case in enumerate(test_tags, 1):
        print(f"{i}. {test_case['name']}")
        print(f"   Input tags: {test_case['tags']}")
        
        # Test validering og rensning
        cleaned_tags = _validate_and_clean_tags(test_case['tags'], test_case['text'])
        print(f"   Rensede tags: {cleaned_tags}")
        
        # Test kategorisering
        categorized = _categorize_tags(cleaned_tags)
        print(f"   Kategorier:")
        for category, tags in categorized.items():
            if tags:
                print(f"     - {category}: {tags}")
        print()

if __name__ == "__main__":
    test_adaptive_tags()
    test_tag_quality() 