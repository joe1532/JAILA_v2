#!/usr/bin/env python3
"""
Targeted improvement for 75%+ preservation
"""

import os
import sys
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.llm.llm_manager import LLMManager, LLMConfig
from core.analysis.generic_evaluator import evaluate_subquery_preservation

def test_targeted_improvement():
    """Test targeted approaches for svage kategorier"""
    
    query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    print("TARGETED IMPROVEMENT FOR 75%+ PRESERVATION")
    print("Fokus på svage kategorier: platforme, ejendomme, juridiske referencer")
    print("=" * 70)
    
    # Strategy: Mandatory inclusion of weak categories
    mandatory_prompt = f"""Du laver juridiske delspørgsmål med OBLIGATORISK inkludering af disse elementer:

KRITISKE ELEMENTER DER ALDRIG MÅ UDELADES:
1. Tidsperioder: "7 måneder" og "i samme periode" 
2. Platforme: "via en platform"
3. Ejendomstype: "danske helårsbolig" 
4. Juridiske love: "Kildeskatteloven" og "Ligningsloven"
5. Geografisk: "Tyskland" 
6. Ansættelse: "dansk arbejdsgiver"

REGEL: Hvert delspørgsmål skal inkludere ALLE relevante elementer fra listen ovenfor.

Eksempel KORREKT delspørgsmål:
"Hvordan beskattes lejeindtægt fra danske helårsbolig via en platform ifølge Ligningsloven, når ejeren er udstationeret til Tyskland i 7 måneder?"

Lav 3-4 delspørgsmål hvor du CHECKER at alle relevante kritiske elementer er inkluderet.

JSON format:
[
  {{
    "topic": "emneområde",
    "sub_question": "Spørgsmål med ALLE relevante kritiske elementer inkluderet"
  }}
]

Original spørgsmål: {query}"""
    
    try:
        llm_config = LLMConfig()
        llm_manager = LLMManager(llm_config)
        
        print("🎯 TESTING: MANDATORY INCLUSION STRATEGY")
        print("-" * 50)
        
        response = llm_manager.generate(prompt=mandatory_prompt)
        
        # Parse response
        try:
            json_content = response.content.strip()
            if "```json" in json_content:
                json_content = json_content.split("```json")[1].split("```")[0]
            elif "```" in json_content:
                json_content = json_content.split("```")[1].split("```")[0]
            
            subqueries = json.loads(json_content.strip())
            
            print(f"Generated {len(subqueries)} subqueries:")
            for i, sq in enumerate(subqueries, 1):
                print(f"{i}. {sq.get('topic', 'N/A')}")
                print(f"   {sq.get('sub_question', 'N/A')}")
                print()
            
            # Evaluate
            eval_result = evaluate_subquery_preservation(query, subqueries)
            
            print(f"📊 PRESERVATION RESULTS:")
            print("-" * 30)
            print(f"Overall preservation: {eval_result['overall_preservation']:.1f}%")
            
            # Check specific weak categories
            weak_categories = ['teknologi_platforme', 'ejendomme', 'juridiske_referencer', 'tidsperioder']
            
            print(f"\nWeak category analysis:")
            for result in eval_result['subquery_results']:
                best_improvements = []
                for category in weak_categories:
                    if category in result['preservation_details']:
                        details = result['preservation_details'][category]
                        if details['original_count'] > 0 and details['score'] > 0:
                            best_improvements.append(f"{category}: {details['score']:.0f}%")
                
                if best_improvements:
                    print(f"  Improvements: {', '.join(best_improvements)}")
            
            # Success check
            if eval_result['overall_preservation'] >= 75:
                print(f"\n🎉 SUCCESS! Target reached: {eval_result['overall_preservation']:.1f}%")
                
                print(f"\nStrong categories:")
                for result in eval_result['subquery_results']:
                    for category, details in result['preservation_details'].items():
                        if details['original_count'] > 0 and details['score'] >= 90:
                            print(f"  {category}: {details['score']:.0f}% ✅")
                            
            elif eval_result['overall_preservation'] >= 65:
                print(f"\n✅ GOOD IMPROVEMENT: {eval_result['overall_preservation']:.1f}%")
                print("Close to target - tweaks needed")
                
            else:
                print(f"\n🔄 PARTIAL IMPROVEMENT: {eval_result['overall_preservation']:.1f}%")
                print("Need stronger approach")
            
            # Detailed category breakdown
            print(f"\nDETAILED BREAKDOWN:")
            print("-" * 25)
            
            category_best = {}
            for result in eval_result['subquery_results']:
                for category, details in result['preservation_details'].items():
                    if details['original_count'] > 0:
                        if category not in category_best or details['score'] > category_best[category]:
                            category_best[category] = details['score']
            
            for category, best_score in category_best.items():
                status = "🎯" if best_score >= 75 else "⚠️" if best_score >= 50 else "❌"
                print(f"{category}: {best_score:.0f}% {status}")
                
        except json.JSONDecodeError as e:
            print(f"JSON parsing failed: {e}")
            print(f"Response: {response.content[:300]}...")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_targeted_improvement() 