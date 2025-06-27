#!/usr/bin/env python3
"""
Test "Smart Clean" prompt - best of both worlds
"""

import os
import sys
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.llm.llm_manager import LLMManager, LLMConfig
from core.analysis.generic_evaluator import evaluate_subquery_preservation

def test_smart_clean():
    """Test smart clean prompt"""
    
    query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    print("TEST: SMART CLEAN PROMPT")
    print("Kombinerer simplicitet med faktuel bevarelse")
    print("=" * 60)
    
    smart_clean_prompt = f"""Du er en juridisk analytiker, der nedbryder komplekse spørgsmål til præcise delspørgsmål for juridisk søgning.

Opgave: Nedbryd spørgsmålet i 3-5 selvstændige delspørgsmål, hvor hver bevarer **alle specifikke faktuelle detaljer** fra originalspørgsmålet (tidsperioder, beløb, geografiske steder, tekniske termer, etc.).

For hvert delspørgsmål:
1. Identificer det relevante emneområde
2. Formuler et præcist juridisk spørgsmål
3. **Bevar alle konkrete facts** fra originalspørgsmålet

Vigtigt: 
- Bevar specifikke tidsperioder, geografiske navne, beløb og tekniske detaljer
- Formulér som rene spørgsmål uden vurderinger
- Hver delspørgsmål skal kunne søges præcist i juridisk database

JSON format:
[
  {{
    "topic": "emneområde",
    "sub_question": "Præcist spørgsmål med alle relevante facts bevaret"
  }}
]

Spørgsmål: {query}"""
    
    try:
        llm_config = LLMConfig()
        llm_manager = LLMManager(llm_config)
        
        response = llm_manager.generate(
            prompt=smart_clean_prompt,
            system_prompt=None
        )
        
        print(f"Cost: ${response.cost:.4f}")
        
        # Parse response
        try:
            json_content = response.content.strip()
            if "```json" in json_content:
                json_content = json_content.split("```json")[1].split("```")[0]
            elif "```" in json_content:
                json_content = json_content.split("```")[1].split("```")[0]
            
            data = json.loads(json_content.strip())
            
            # Convert to evaluation format
            subqueries = []
            for item in data:
                subqueries.append({
                    'query': item.get('sub_question', ''),
                    'emneområde': item.get('topic', '')
                })
            
            print(f"\nGenerated {len(subqueries)} subqueries:")
            for i, sq in enumerate(subqueries, 1):
                print(f"{i}. {sq['emneområde']}: {sq['query']}")
            
            # Evaluate
            print(f"\n📊 EVALUERING:")
            print("-" * 30)
            
            eval_result = evaluate_subquery_preservation(query, subqueries)
            print(f"Factual preservation: {eval_result['overall_preservation']:.1f}%")
            print(f"Cost: ${response.cost:.4f}")
            print(f"Antal subqueries: {len(subqueries)}")
            
            # Category breakdown
            print(f"\nKategori-opdeling:")
            for result in eval_result['subquery_results']:
                best_categories = []
                for cat, details in result['preservation_details'].items():
                    if details['original_count'] > 0 and details['score'] >= 75:
                        best_categories.append(f"{cat} ({details['score']:.0f}%)")
                
                if best_categories:
                    print(f"  Stærke kategorier: {', '.join(best_categories)}")
            
            # Final assessment
            score = eval_result['overall_preservation']
            if score >= 55:
                print(f"\n✅ SMART CLEAN SUCCESS! Bevarer både simplicitet og facts")
            elif score >= 40:
                print(f"\n🔶 Delvis success - bedre balance men kan forbedres")
            else:
                print(f"\n❌ Behøver mere arbejde")
                
        except json.JSONDecodeError as e:
            print(f"JSON parsing failed: {e}")
            print(f"Response: {response.content[:300]}...")
            
    except Exception as e:
        print(f"Test failed: {e}")

if __name__ == "__main__":
    test_smart_clean() 