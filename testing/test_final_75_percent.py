#!/usr/bin/env python3
"""
Final test for 75%+ preservation with correct format
"""

import os
import sys
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.llm.llm_manager import LLMManager, LLMConfig
from core.analysis.generic_evaluator import evaluate_subquery_preservation

def test_final_75_percent():
    """Final push til 75%+ med korrekt format"""
    
    query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    print("FINAL PUSH FOR 75%+ PRESERVATION")
    print("=" * 50)
    
    # Ultra-detailed prompt med eksplicit kopiering
    ultra_detailed_prompt = f"""Du er juridisk analytiker. Lav 3-4 delspørgsmål med MAKSIMAL bevarelse af facts.

KRITISK: Du skal KOPIERE disse EKSAKTE fraser i hvert relevant delspørgsmål:

OBLIGATORISKE FRASER (kopier eksakt):
- "udstationeres af sin arbejdsgiver til Tyskland i 7 måneder"
- "i samme periode" 
- "danske helårsbolig via en platform"
- "løn fra den danske arbejdsgiver"
- "lejeindtægt fra boligen"
- "Kildeskatteloven og Ligningsloven"
- "mulighed for bundfradrag"

EKSEMPEL på KORREKT delspørgsmål:
"Hvordan beskattes løn fra den danske arbejdsgiver når en dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder ifølge Kildeskatteloven?"

JSON format (vigtigt - brug 'sub_question'):
[
  {{
    "topic": "emneområde",
    "sub_question": "Komplet spørgsmål med kopierede eksakte fraser"
  }}
]

Original: {query}"""
    
    try:
        llm_config = LLMConfig()
        llm_manager = LLMManager(llm_config)
        
        print("🎯 ULTRA-DETAILED COPY APPROACH")
        print("-" * 40)
        
        response = llm_manager.generate(prompt=ultra_detailed_prompt)
        
        print(f"Response received")
        
        # Parse with correct format conversion
        try:
            json_content = response.content.strip()
            if "```json" in json_content:
                json_content = json_content.split("```json")[1].split("```")[0]
            elif "```" in json_content:
                json_content = json_content.split("```")[1].split("```")[0]
            
            raw_data = json.loads(json_content.strip())
            
            # KORREKT format konvertering
            subqueries = []
            for item in raw_data:
                subqueries.append({
                    'query': item.get('sub_question', ''),  # Konverter til 'query'
                    'emneområde': item.get('topic', '')
                })
            
            print(f"Generated {len(subqueries)} subqueries:")
            for i, sq in enumerate(subqueries, 1):
                print(f"\n{i}. {sq['emneområde']}")
                print(f"   {sq['query']}")
            
            # Evaluate med korrekt format
            eval_result = evaluate_subquery_preservation(query, subqueries)
            
            print(f"\n📊 FINAL RESULTS:")
            print("=" * 30)
            print(f"Overall preservation: {eval_result['overall_preservation']:.1f}%")
            
            if eval_result['overall_preservation'] >= 75:
                print(f"🎉 SUCCESS! Target 75%+ reached!")
            elif eval_result['overall_preservation'] >= 65:
                print(f"✅ Very close! Just need small tweaks")  
            elif eval_result['overall_preservation'] >= 55:
                print(f"📈 Good progress, but need more work")
            else:
                print(f"❌ Still needs significant improvement")
            
            # Category analysis
            print(f"\nCategory Performance:")
            category_best = {}
            for result in eval_result['subquery_results']:
                for category, details in result['preservation_details'].items():
                    if details['original_count'] > 0:
                        if category not in category_best or details['score'] > category_best[category]:
                            category_best[category] = details['score']
            
            for category, best_score in sorted(category_best.items()):
                if best_score >= 90:
                    status = "🌟 Excellent"
                elif best_score >= 75:
                    status = "🎯 Target"
                elif best_score >= 50:
                    status = "⚠️ Needs work"
                else:
                    status = "❌ Poor"
                
                print(f"  {category}: {best_score:.0f}% {status}")
            
            # Success analysis
            excellent_categories = [cat for cat, score in category_best.items() if score >= 90]
            target_categories = [cat for cat, score in category_best.items() if score >= 75]
            
            print(f"\n📈 ANALYSIS:")
            print(f"Excellent (90%+): {len(excellent_categories)}")
            print(f"Target (75%+): {len(target_categories)}")
            print(f"Total categories: {len(category_best)}")
            
            if len(target_categories) >= len(category_best) * 0.75:
                print(f"✅ Most categories hitting target!")
            else:
                print(f"🔄 Need to improve weaker categories")
                
        except json.JSONDecodeError as e:
            print(f"JSON parsing failed: {e}")
            print(f"Raw response: {response.content[:500]}...")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_final_75_percent() 