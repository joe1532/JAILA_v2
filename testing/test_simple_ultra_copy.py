#!/usr/bin/env python3
"""
Simpel test af ultra-copy approach
"""

import os
import sys
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.llm.llm_manager import LLMManager, LLMConfig
from core.analysis.generic_evaluator import evaluate_subquery_preservation

def test_simple_ultra_copy():
    """Simpel test af hvad ultra-copy genererer"""
    
    query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform."
    
    # Ultra-copy prompt (simplified)
    ultra_copy_prompt = f"""Lav 3 juridiske delspørgsmål. KOPIÉR disse fraser direkte:

- "udstationeres af sin arbejdsgiver til Tyskland i 7 måneder"
- "danske helårsbolig via en platform" 
- "i samme periode"

JSON:
[
  {{"topic": "emne", "sub_question": "spørgsmål med kopierede fraser"}}
]

Spørgsmål: {query}"""
    
    try:
        llm_config = LLMConfig()
        llm_manager = LLMManager(llm_config)
        
        print("SIMPEL ULTRA-COPY TEST")
        print("=" * 40)
        print(f"Spørgsmål: {query}")
        print()
        
        response = llm_manager.generate(prompt=ultra_copy_prompt)
        
        print("RAW RESPONSE:")
        print(response.content)
        print("\n" + "=" * 40)
        
        # Parse
        try:
            json_str = response.content.strip()
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]
            
            data = json.loads(json_str.strip())
            
            print("GENEREREDE DELSPØRGSMÅL:")
            for i, item in enumerate(data, 1):
                print(f"{i}. {item.get('topic', 'N/A')}")
                print(f"   {item.get('sub_question', 'N/A')}")
                print()
            
            # Convert to evaluation format
            subqueries = []
            for item in data:
                subqueries.append({
                    'query': item.get('sub_question', ''),
                    'emneområde': item.get('topic', '')
                })
            
            # Quick evaluation
            eval_result = evaluate_subquery_preservation(query, subqueries)
            print(f"PRESERVATION SCORE: {eval_result['overall_preservation']:.1f}%")
            
            if eval_result['overall_preservation'] >= 75:
                print("🎉 Ultra-copy virker!")
            else:
                print("🔄 Kunne være bedre")
                
        except json.JSONDecodeError as e:
            print(f"JSON error: {e}")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_simple_ultra_copy() 