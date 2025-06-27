#!/usr/bin/env python3
"""
Test script for hybrid prompt: Simple juridical + factual preservation
"""

import os
import sys
import json
from typing import Dict, Any

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.llm.llm_manager import LLMManager, LLMConfig
from core.analysis.query_analyzer import QueryAnalyzer
from core.analysis.hybrid_prompt import build_hybrid_prompt

def test_hybrid_prompt():
    """Test the hybrid prompt: simple juridical + factual preservation"""
    
    # Test query
    query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    print("TESTING HYBRID PROMPT")
    print("Simple Juridical Approach + Factual Preservation")
    print("=" * 80)
    print(f"Query: {query}")
    print("\n" + "=" * 80)
    
    try:
        # Initialize components
        llm_config = LLMConfig()
        llm_manager = LLMManager(llm_config)
        analyzer = QueryAnalyzer()
        
        # Analyze query
        print("Analyzing query...")
        analysis = analyzer.analyze_query(query)
        
        print(f"Complexity: {analysis.complexity.complexity.value}")
        print(f"Legal entities: {analysis.legal_entities}")
        
        # Build hybrid prompt
        print("\nBuilding hybrid prompt...")
        prompt = build_hybrid_prompt(query, analysis, "multi_concept")
        
        print(f"Prompt length: {len(prompt)} characters")
        print("\n" + "-" * 40)
        print("PROMPT PREVIEW:")
        print("-" * 40)
        print(prompt[:600] + "..." if len(prompt) > 600 else prompt)
        print("-" * 40)
        
        # Call GPT-4o
        print("\nCalling GPT-4o with hybrid prompt...")
        llm_response = llm_manager.generate(
            prompt=prompt,
            system_prompt=None
        )
        
        response = llm_response.content
        print(f"Response received ({len(response)} characters)")
        print(f"Cost: ${llm_response.cost:.4f}")
        
        # Parse response
        print("\nPARSING RESULTS:")
        print("=" * 50)
        
        try:
            # Clean and parse JSON
            clean_response = response
            if "```json" in response:
                clean_response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                clean_response = response.split("```")[1].split("```")[0]
                
            data = json.loads(clean_response.strip())
            
            print(f"Type: {data.get('type', 'Unknown')}")
            print(f"Reasoning: {data.get('reasoning', 'None')}")
            print(f"Number of subqueries: {len(data.get('subqueries', []))}")
            
            print("\nGENERATED SUBQUERIES:")
            print("-" * 50)
            
            # Define critical facts to track
            critical_facts = {
                "7 måneder": "7 måneder",
                "Tyskland": "Tyskland", 
                "udstationeres af arbejdsgiver": "udstationeres af arbejdsgiver",
                "danske arbejdsgiver": "danske arbejdsgiver",
                "platform": "platform",
                "danske helårsbolig": "danske helårsbolig",
                "løn": "løn",
                "lejeindtægt": "lejeindtægt",
                "Kildeskatteloven": "Kildeskatteloven",
                "Ligningsloven": "Ligningsloven",
                "bundfradrag": "bundfradrag"
            }
            
            total_preservation_score = 0
            
            for i, sq in enumerate(data.get('subqueries', []), 1):
                print(f"\n{i}. ID: {sq.get('id', 'N/A')}")
                print(f"   Query: {sq.get('query', 'N/A')}")
                print(f"   Emneomraade: {sq.get('emneområde', 'N/A')}")
                print(f"   Priority: {sq.get('priority', 'N/A')}")
                
                # Check factual preservation
                query_text = sq.get('query', '').lower()
                preserved_facts = []
                missing_facts = []
                
                for key, fact in critical_facts.items():
                    if fact.lower() in query_text:
                        preserved_facts.append(fact)
                    else:
                        missing_facts.append(fact)
                
                preservation_pct = (len(preserved_facts) / len(critical_facts)) * 100
                total_preservation_score += preservation_pct
                
                print(f"   Preserved facts ({len(preserved_facts)}/{len(critical_facts)}): {preserved_facts}")
                print(f"   Missing facts: {missing_facts}")
                print(f"   Preservation score: {preservation_pct:.1f}%")
            
            # Overall assessment
            print("\nOVERALL ASSESSMENT:")
            print("=" * 50)
            
            avg_preservation = total_preservation_score / len(data.get('subqueries', [])) if data.get('subqueries') else 0
            
            print(f"Average factual preservation: {avg_preservation:.1f}%")
            print(f"Juridical focus: {'Good' if any('skattepligt' in sq.get('emneområde', '').lower() or 'beskatning' in sq.get('emneområde', '').lower() for sq in data.get('subqueries', [])) else 'Needs improvement'}")
            print(f"Technical complexity: {'Simple' if len(prompt) < 2000 else 'Complex'}")
            print(f"Cost efficiency: ${llm_response.cost:.4f}")
            
            # Improvement assessment
            if avg_preservation > 50:
                print("IMPROVEMENT STATUS: SUCCESS - Much better factual preservation!")
            elif avg_preservation > 30:
                print("IMPROVEMENT STATUS: PARTIAL - Some improvement in factual preservation")
            else:
                print("IMPROVEMENT STATUS: NEEDS WORK - Still losing too many facts")
            
            # Print raw JSON for verification
            print(f"\nRAW JSON RESPONSE:")
            print("-" * 30)
            print(json.dumps(data, indent=2, ensure_ascii=False))
            
        except json.JSONDecodeError as e:
            print(f"JSON parsing failed: {e}")
            print(f"Raw response: {response[:500]}...")
            
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_hybrid_prompt() 