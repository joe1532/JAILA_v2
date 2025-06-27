#!/usr/bin/env python3
"""
Test forskellige approaches til at booste factual preservation
"""

import os
import sys
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.llm.llm_manager import LLMManager, LLMConfig
from core.analysis.generic_evaluator import evaluate_subquery_preservation

def test_preservation_boost():
    """Test forskellige approaches til højere preservation"""
    
    query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    print("TESTING PRESERVATION BOOST STRATEGIES")
    print("Mål: 75%+ factual preservation")
    print("=" * 60)
    
    llm_config = LLMConfig()
    llm_manager = LLMManager(llm_config)
    
    # Strategy 1: Explicit fact listing
    print("\n🧪 STRATEGY 1: EXPLICIT FACT EXTRACTION")
    print("-" * 50)
    
    strategy1_prompt = f"""Du er en juridisk analytiker. Din opgave er i to trin:

TRIN 1: Identificer ALLE faktuelle detaljer i spørgsmålet:
- Tidsperioder (måneder, år, perioder)
- Geografiske steder (lande, nationaliteter)  
- Beløb og tal
- Tekniske platforme/systemer
- Juridiske referencer (love, paragraffer)
- Ansættelsesforhold
- Ejendomstyper
- Indkomsttyper

TRIN 2: Nedbryd i 3-4 delspørgsmål hvor HVER delspørgsmål inkluderer ALLE relevante facts fra TRIN 1.

Kritisk: Hvis originalspørgsmålet nævner "7 måneder", skal det stå i ALLE relevante delspørgsmål. Hvis det nævner "Tyskland", skal det stå i ALLE relevante delspørgsmål.

JSON format:
{{
  "extracted_facts": {{
    "tidsperioder": ["list af fundne tidsperioder"],
    "geografiske": ["list af steder/nationaliteter"],
    "love": ["list af juridiske referencer"]
  }},
  "subqueries": [
    {{
      "topic": "emneområde",
      "sub_question": "Spørgsmål med ALLE relevante facts inkluderet"
    }}
  ]
}}

Spørgsmål: {query}"""

    try:
        response1 = llm_manager.generate(prompt=strategy1_prompt)
        
        # Parse and evaluate
        try:
            json_content = response1.content.strip()
            if "```json" in json_content:
                json_content = json_content.split("```json")[1].split("```")[0]
            
            data1 = json.loads(json_content.strip())
            subqueries1 = data1.get('subqueries', [])
            
            print(f"Extracted facts: {data1.get('extracted_facts', {})}")
            print(f"Generated {len(subqueries1)} subqueries")
            
            eval1 = evaluate_subquery_preservation(query, subqueries1)
            print(f"Preservation: {eval1['overall_preservation']:.1f}%")
            
        except Exception as e:
            print(f"Strategy 1 failed: {e}")
            eval1 = None
    
    except Exception as e:
        print(f"Strategy 1 error: {e}")
        eval1 = None
    
    # Strategy 2: Template-based with mandatory fields
    print("\n🧪 STRATEGY 2: TEMPLATE WITH MANDATORY FIELDS")
    print("-" * 50)
    
    strategy2_prompt = f"""Du laver juridiske delspørgsmål med OBLIGATORISKE faktuelle elementer.

For hvert delspørgsmål skal du bruge denne template og udfylde ALLE felter:

Template: "Hvordan [juridisk spørgsmål] når [person/situation] [handling] i [geografisk sted] i [tidsperiode] og [samtidig handling/situation] via [metode/platform] ifølge [specifik lov]?"

Eksempel god udfyldelse:
"Hvordan beskattes lønindkomst når en dansk skatteborger udstationeres til Tyskland i 7 måneder og modtager løn fra dansk arbejdsgiver ifølge Kildeskatteloven?"

Udfyld templaten for 3-4 delspørgsmål baseret på:

Spørgsmål: {query}

JSON format:
[
  {{
    "topic": "emneområde", 
    "sub_question": "Fuldt udfyldt template-spørgsmål"
  }}
]"""

    try:
        response2 = llm_manager.generate(prompt=strategy2_prompt)
        
        try:
            json_content = response2.content.strip()
            if "```json" in json_content:
                json_content = json_content.split("```json")[1].split("```")[0]
            
            subqueries2 = json.loads(json_content.strip())
            
            print(f"Generated {len(subqueries2)} template-based subqueries")
            for i, sq in enumerate(subqueries2, 1):
                print(f"{i}. {sq.get('sub_question', '')[:100]}...")
            
            eval2 = evaluate_subquery_preservation(query, subqueries2)
            print(f"Preservation: {eval2['overall_preservation']:.1f}%")
            
        except Exception as e:
            print(f"Strategy 2 failed: {e}")
            eval2 = None
    
    except Exception as e:
        print(f"Strategy 2 error: {e}")
        eval2 = None

    # Strategy 3: Copying approach
    print("\n🧪 STRATEGY 3: COPY-PASTE CRITICAL FACTS")
    print("-" * 50)
    
    strategy3_prompt = f"""Du er en juridisk analytiker der KOPIERER kritiske facts direkte.

Instruktion: Tag disse EKSAKTE fraser og inkludér dem ORDRET i relevante delspørgsmål:
- "udstationeres af sin arbejdsgiver til Tyskland i 7 måneder"
- "danske helårsbolig via en platform" 
- "løn fra den danske arbejdsgiver og lejeindtægt fra boligen"
- "Kildeskatteloven og Ligningsloven"
- "i samme periode"

Lav 3-4 delspørgsmål hvor du KOPIERER de relevante fraser direkte ind.

Eksempel: "Hvordan skal løn fra den danske arbejdsgiver beskattes når personen udstationeres af sin arbejdsgiver til Tyskland i 7 måneder ifølge Kildeskatteloven?"

JSON format:
[
  {{
    "topic": "emneområde",
    "sub_question": "Spørgsmål med kopierede eksakte fraser"
  }}
]

Original spørgsmål: {query}"""

    try:
        response3 = llm_manager.generate(prompt=strategy3_prompt)
        
        try:
            json_content = response3.content.strip()
            if "```json" in json_content:
                json_content = json_content.split("```json")[1].split("```")[0]
            
            subqueries3 = json.loads(json_content.strip())
            
            print(f"Generated {len(subqueries3)} copy-paste subqueries")
            
            eval3 = evaluate_subquery_preservation(query, subqueries3)
            print(f"Preservation: {eval3['overall_preservation']:.1f}%")
            
        except Exception as e:
            print(f"Strategy 3 failed: {e}")
            eval3 = None
    
    except Exception as e:
        print(f"Strategy 3 error: {e}")
        eval3 = None

    # Comparison
    print(f"\n🏆 RESULTATER:")
    print("=" * 40)
    
    results = []
    if eval1: results.append(("Strategy 1 (Explicit Facts)", eval1['overall_preservation']))
    if eval2: results.append(("Strategy 2 (Template)", eval2['overall_preservation']))  
    if eval3: results.append(("Strategy 3 (Copy-Paste)", eval3['overall_preservation']))
    
    if results:
        results.sort(key=lambda x: x[1], reverse=True)
        
        for name, score in results:
            status = "🎯 TARGET!" if score >= 75 else "❌ Not enough"
            print(f"{name}: {score:.1f}% {status}")
        
        best_name, best_score = results[0]
        print(f"\n🥇 WINNER: {best_name} ({best_score:.1f}%)")
        
        if best_score >= 75:
            print("✅ SUCCESS! Vi har fundet en løsning der rammer målet!")
        else:
            print("📈 Forbedring, men vi skal højere op...")

if __name__ == "__main__":
    test_preservation_boost() 