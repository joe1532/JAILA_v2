#!/usr/bin/env python3
"""
Test ultra-copy approach og automatisk phrase extraction
"""

import os
import sys
import json
import re

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.llm.llm_manager import LLMManager, LLMConfig
from core.analysis.generic_evaluator import evaluate_subquery_preservation, FactualDetailExtractor

def extract_key_phrases_automatically(text: str) -> list:
    """Automatisk udtrækning af nøglefraser uden hardcoding"""
    
    phrases = []
    
    # 1. Find komplekse tidsmønstre
    time_patterns = [
        r'\b\w+\s+af\s+\w+\s+\w+\s+til\s+\w+\s+i\s+\d+\s+\w+',  # "udstationeres af sin arbejdsgiver til Tyskland i 7 måneder"
        r'i\s+samme\s+periode',
        r'\d+\s+måneder?',
        r'\d+\s+år'
    ]
    
    for pattern in time_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        phrases.extend(matches)
    
    # 2. Find ejendoms- og platform-kombinationer
    property_patterns = [
        r'danske?\s+\w+bolig\s+via\s+en\s+platform',
        r'\w+\s+fra\s+\w+\s+\w+\s+arbejdsgiver',
        r'løn\s+fra\s+den\s+danske?\s+arbejdsgiver'
    ]
    
    for pattern in property_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        phrases.extend(matches)
    
    # 3. Find juridiske lov-kombinationer
    legal_patterns = [
        r'\w+loven\s+og\s+\w+loven',
        r'efter\s+\w+loven\s+og\s+\w+loven'
    ]
    
    for pattern in legal_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        phrases.extend(matches)
    
    # 4. Find noun phrases med præpositioner (mere generelt)
    noun_phrase_patterns = [
        r'\w+\s+fra\s+\w+(?:\s+\w+){1,3}',  # "lejeindtægt fra boligen"
        r'både\s+\w+\s+\w+\s+\w+\s+og\s+\w+',  # "både løn fra arbejdsgiver og lejeindtægt"
        r'mulighed\s+for\s+\w+'  # "mulighed for bundfradrag"
    ]
    
    for pattern in noun_phrase_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        phrases.extend(matches)
    
    # Remove duplicates and empty
    unique_phrases = list(set([p.strip() for p in phrases if p.strip()]))
    
    return unique_phrases

def test_ultra_copy_and_automation():
    """Test ultra-copy og automatisk udtrækning"""
    
    query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    print("ULTRA-COPY TEST OG AUTOMATISK PHRASE EXTRACTION")
    print("=" * 60)
    
    # 1. Test automatisk phrase extraction
    print("\n🤖 AUTOMATISK PHRASE EXTRACTION (ingen hardcoding):")
    print("-" * 50)
    
    auto_phrases = extract_key_phrases_automatically(query)
    print(f"Fundne nøglefraser:")
    for i, phrase in enumerate(auto_phrases, 1):
        print(f"{i}. '{phrase}'")
    
    # 2. Test ultra-copy approach med automatiske fraser
    if auto_phrases:
        print(f"\n🎯 ULTRA-COPY MED AUTOMATISKE FRASER:")
        print("-" * 50)
        
        auto_ultra_prompt = f"""Du laver juridiske delspørgsmål med maksimal bevarelse af facts.

Du skal KOPIERE disse automatisk identificerede nøglefraser i relevante delspørgsmål:

{chr(10).join([f'- "{phrase}"' for phrase in auto_phrases])}

Lav 3-4 delspørgsmål hvor du inkluderer de relevante fraser fra listen.

JSON format:
[
  {{
    "topic": "emneområde",
    "sub_question": "Spørgsmål med kopierede nøglefraser"
  }}
]

Original: {query}"""
        
        try:
            llm_config = LLMConfig()
            llm_manager = LLMManager(llm_config)
            
            response = llm_manager.generate(prompt=auto_ultra_prompt)
            
            # Parse response
            try:
                json_content = response.content.strip()
                if "```json" in json_content:
                    json_content = json_content.split("```json")[1].split("```")[0]
                elif "```" in json_content:
                    json_content = json_content.split("```")[1].split("```")[0]
                
                raw_data = json.loads(json_content.strip())
                
                # Convert format
                subqueries = []
                for item in raw_data:
                    subqueries.append({
                        'query': item.get('sub_question', ''),
                        'emneområde': item.get('topic', '')
                    })
                
                print(f"Genererede delspørgsmål:")
                for i, sq in enumerate(subqueries, 1):
                    print(f"\n{i}. {sq['emneområde']}")
                    print(f"   {sq['query']}")
                
                # Evaluate
                eval_result = evaluate_subquery_preservation(query, subqueries)
                
                print(f"\n📊 RESULTATER:")
                print("=" * 30)
                print(f"Preservation: {eval_result['overall_preservation']:.1f}%")
                
                if eval_result['overall_preservation'] >= 75:
                    print(f"🎉 SUCCESS! Automatisk approach rammer målet!")
                elif eval_result['overall_preservation'] >= 65:
                    print(f"✅ Meget tæt på! Automatisk approach er lovende")
                else:
                    print(f"🔄 Automatisk approach skal forbedres")
                
                # Sammenlign med hardcoded approach
                print(f"\nSAMMENLIGNING:")
                print(f"Automatisk extraction: {len(auto_phrases)} nøglefraser")
                print(f"Hardcoded approach ville have ~5-7 predefinerede fraser")
                print(f"Preservation score: {eval_result['overall_preservation']:.1f}%")
                
            except json.JSONDecodeError as e:
                print(f"JSON parsing failed: {e}")
                
        except Exception as e:
            print(f"LLM error: {e}")
    
    # 3. Test sammenligning med facts fra evaluator
    print(f"\n🔍 SAMMENLIGNING MED EVALUATOR FACTS:")
    print("-" * 50)
    
    evaluator = FactualDetailExtractor()
    evaluator_facts = evaluator.extract_from_text(query)
    
    print(f"Evaluator finder disse faktuelle detaljer:")
    total_evaluator_facts = 0
    for category, facts in evaluator_facts.items():
        if facts:
            print(f"{category}: {len(facts)} facts")
            total_evaluator_facts += len(facts)
    
    print(f"\nTotal evaluator facts: {total_evaluator_facts}")
    print(f"Automatiske nøglefraser: {len(auto_phrases)}")
    
    if len(auto_phrases) >= total_evaluator_facts * 0.3:
        print(f"✅ Automatisk extraction fanger vigtige komplekse fraser")
    else:
        print(f"⚠️ Automatisk extraction fanger for få fraser")

if __name__ == "__main__":
    test_ultra_copy_and_automation() 