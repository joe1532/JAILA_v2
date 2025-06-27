#!/usr/bin/env python3
"""
Debug preservation evaluation
"""

import os
import sys
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.llm.llm_manager import LLMManager, LLMConfig
from core.analysis.generic_evaluator import evaluate_subquery_preservation

def debug_preservation():
    """Debug hvad der går galt"""
    
    query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform."
    
    # Simple test med copy-paste approach
    copy_paste_prompt = f"""Lav 2 juridiske delspørgsmål hvor du KOPIERER disse eksakte fraser:

Eksakte fraser at kopiere:
- "udstationeres af sin arbejdsgiver til Tyskland i 7 måneder"
- "danske helårsbolig via en platform"

JSON format:
[
  {{
    "topic": "international beskatning",
    "sub_question": "Hvordan beskattes løn når en person udstationeres af sin arbejdsgiver til Tyskland i 7 måneder?"
  }},
  {{
    "topic": "ejendomsbeskatning", 
    "sub_question": "Hvordan beskattes lejeindtægt fra danske helårsbolig via en platform?"
  }}
]

Original: {query}"""
    
    print("DEBUG: Simple copy-paste test")
    print("-" * 40)
    
    try:
        llm_config = LLMConfig()
        llm_manager = LLMManager(llm_config)
        
        response = llm_manager.generate(prompt=copy_paste_prompt)
        
        print(f"RAW RESPONSE:")
        print(response.content)
        print(f"\n" + "=" * 50)
        
        # Try to parse
        try:
            json_content = response.content.strip()
            if "```json" in json_content:
                json_content = json_content.split("```json")[1].split("```")[0]
            elif "```" in json_content:
                json_content = json_content.split("```")[1].split("```")[0]
            
            print(f"EXTRACTED JSON:")
            print(json_content)
            print(f"\n" + "=" * 50)
            
            subqueries = json.loads(json_content.strip())
            
            print(f"PARSED SUBQUERIES:")
            for i, sq in enumerate(subqueries, 1):
                print(f"{i}. {sq}")
            
            print(f"\n" + "=" * 50)
            print(f"EVALUATION:")
            
            eval_result = evaluate_subquery_preservation(query, subqueries)
            
            print(f"Overall preservation: {eval_result['overall_preservation']:.1f}%")
            print(f"Total original facts: {eval_result['total_original_facts']}")
            
            print(f"\nDetailed results:")
            for i, result in enumerate(eval_result['subquery_results'], 1):
                print(f"\nSubquery {i}: {result['subquery']['sub_question']}")
                print(f"Preservation: {result['preservation_score']:.1f}%")
                
                for category, details in result['preservation_details'].items():
                    if details['original_count'] > 0:
                        print(f"  {category}: {details['preserved_count']}/{details['original_count']} ({details['score']:.1f}%)")
                        if details['preserved_facts']:
                            print(f"    Preserved: {details['preserved_facts']}")
            
        except json.JSONDecodeError as e:
            print(f"JSON parsing failed: {e}")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_preservation() 