#!/usr/bin/env python3
"""
Test script for two-step prompt: Identify facts first, then create subqueries
"""

import os
import sys
import json
from typing import Dict, Any

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.llm.llm_manager import LLMManager, LLMConfig
from core.analysis.query_analyzer import QueryAnalyzer
from core.analysis.twostep_prompt import build_twostep_prompt

def test_twostep_prompt():
    """Test the two-step prompt approach"""
    
    # Test query
    query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    print("TESTING TWO-STEP PROMPT")
    print("Step 1: Identify Facts | Step 2: Create Subqueries")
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
        
        # Build two-step prompt
        print("\nBuilding two-step prompt...")
        prompt = build_twostep_prompt(query, analysis, "multi_concept")
        
        print(f"Prompt length: {len(prompt)} characters")
        print("\n" + "-" * 40)
        print("PROMPT PREVIEW:")
        print("-" * 40)
        print(prompt[:700] + "..." if len(prompt) > 700 else prompt)
        print("-" * 40)
        
        # Call GPT-4o
        print("\nCalling GPT-4o with two-step prompt...")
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
            
            # ANALYZE STEP 1: Faktuel identifikation
            print("STEP 1: FAKTUEL IDENTIFIKATION")
            print("-" * 30)
            step1_facts = data.get('step1_faktuelle_detaljer', {})
            
            total_identified_facts = 0
            for category, facts in step1_facts.items():
                if facts:  # Not empty
                    print(f"{category}: {facts}")
                    total_identified_facts += len(facts)
            
            print(f"Total identified facts: {total_identified_facts}")
            
            # ANALYZE STEP 2: Subqueries
            print(f"\nSTEP 2: SUBQUERIES")
            print("-" * 30)
            print(f"Type: {data.get('type', 'Unknown')}")
            print(f"Reasoning: {data.get('reasoning', 'None')}")
            
            subqueries = data.get('step2_subqueries', [])
            print(f"Number of subqueries: {len(subqueries)}")
            
            # Define original critical facts for comparison
            original_critical_facts = {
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
            
            print("\nSUBQUERY ANALYSIS:")
            print("-" * 50)
            
            total_preservation_score = 0
            
            for i, sq in enumerate(subqueries, 1):
                print(f"\n{i}. ID: {sq.get('id', 'N/A')}")
                print(f"   Query: {sq.get('query', 'N/A')}")
                print(f"   Emneomraade: {sq.get('emneområde', 'N/A')}")
                print(f"   Priority: {sq.get('priority', 'N/A')}")
                print(f"   Claimed included facts: {sq.get('inkluderede_fakta', [])}")
                
                # Check actual factual preservation in query text
                query_text = sq.get('query', '').lower()
                preserved_facts = []
                missing_facts = []
                
                for key, fact in original_critical_facts.items():
                    if fact.lower() in query_text:
                        preserved_facts.append(fact)
                    else:
                        missing_facts.append(fact)
                
                preservation_pct = (len(preserved_facts) / len(original_critical_facts)) * 100
                total_preservation_score += preservation_pct
                
                print(f"   ACTUAL preserved facts ({len(preserved_facts)}/{len(original_critical_facts)}): {preserved_facts}")
                print(f"   ACTUAL missing facts: {missing_facts}")
                print(f"   ACTUAL preservation score: {preservation_pct:.1f}%")
            
            # Overall assessment
            print("\nOVERALL ASSESSMENT:")
            print("=" * 50)
            
            avg_preservation = total_preservation_score / len(subqueries) if subqueries else 0
            
            print(f"Step 1 - Facts identified: {total_identified_facts}")
            print(f"Step 2 - Average factual preservation: {avg_preservation:.1f}%")
            print(f"Juridical focus: {'Good' if any('skattepligt' in sq.get('emneområde', '').lower() or 'beskatning' in sq.get('emneområde', '').lower() for sq in subqueries) else 'Needs improvement'}")
            print(f"Technical complexity: {'Simple' if len(prompt) < 3000 else 'Complex'}")
            print(f"Cost efficiency: ${llm_response.cost:.4f}")
            
            # Success assessment
            if avg_preservation >= 75:
                print("SUCCESS STATUS: EXCELLENT - Target 75%+ achieved!")
            elif avg_preservation >= 60:
                print("SUCCESS STATUS: GOOD - Close to target, minor improvements needed")
            elif avg_preservation >= 45:
                print("SUCCESS STATUS: IMPROVED - Better than hybrid, but still needs work")
            else:
                print("SUCCESS STATUS: NEEDS WORK - Not much improvement over previous attempts")
            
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
    test_twostep_prompt() 