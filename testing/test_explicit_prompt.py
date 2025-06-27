#!/usr/bin/env python3
"""
Test script for explicit copying prompt: Force exact phrase copying
"""

import os
import sys
import json
from typing import Dict, Any

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.llm.llm_manager import LLMManager, LLMConfig
from core.analysis.query_analyzer import QueryAnalyzer
from core.analysis.explicit_prompt import build_explicit_prompt

def test_explicit_prompt():
    """Test the explicit copying prompt approach"""
    
    # Test query
    query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    print("TESTING EXPLICIT COPYING PROMPT")
    print("Force GPT-4o to copy exact phrases from original question")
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
        
        # Build explicit copying prompt
        print("\nBuilding explicit copying prompt...")
        prompt = build_explicit_prompt(query, analysis, "multi_concept")
        
        print(f"Prompt length: {len(prompt)} characters")
        print("\n" + "-" * 40)
        print("PROMPT PREVIEW:")
        print("-" * 40)
        print(prompt[:800] + "..." if len(prompt) > 800 else prompt)
        print("-" * 40)
        
        # Call GPT-4o
        print("\nCalling GPT-4o with explicit copying prompt...")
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
            
            # Show copied phrases identified by GPT-4o
            print("IDENTIFIED PHRASES TO COPY:")
            print("-" * 30)
            copied_phrases = data.get('kopierede_fraser', [])
            for phrase in copied_phrases:
                print(f"- '{phrase}'")
            print(f"Total phrases identified: {len(copied_phrases)}")
            
            # Analyze subqueries
            print(f"\nSUBQUERIES ANALYSIS:")
            print("-" * 30)
            print(f"Type: {data.get('type', 'Unknown')}")
            print(f"Reasoning: {data.get('reasoning', 'None')}")
            
            subqueries = data.get('subqueries', [])
            print(f"Number of subqueries: {len(subqueries)}")
            
            # Define original critical facts for exact matching
            exact_critical_phrases = [
                "7 måneder",
                "Tyskland", 
                "udstationeres af sin arbejdsgiver",
                "danske arbejdsgiver",
                "platform",
                "danske helårsbolig",
                "løn fra den danske arbejdsgiver",
                "lejeindtægt",
                "Kildeskatteloven",
                "Ligningsloven", 
                "bundfradrag"
            ]
            
            print("\nDETAILED SUBQUERY ANALYSIS:")
            print("-" * 50)
            
            total_exact_preservation_score = 0
            
            for i, sq in enumerate(subqueries, 1):
                print(f"\n{i}. ID: {sq.get('id', 'N/A')}")
                print(f"   Query: {sq.get('query', 'N/A')}")
                print(f"   Emneomraade: {sq.get('emneområde', 'N/A')}")
                print(f"   Priority: {sq.get('priority', 'N/A')}")
                print(f"   Claimed copied phrases: {sq.get('kopierede_fraser_brugt', [])}")
                
                # Check EXACT phrase preservation in query text
                query_text = sq.get('query', '')
                exactly_preserved = []
                missing_phrases = []
                
                for phrase in exact_critical_phrases:
                    if phrase in query_text:  # Exact match, case sensitive
                        exactly_preserved.append(phrase)
                    else:
                        missing_phrases.append(phrase)
                
                exact_preservation_pct = (len(exactly_preserved) / len(exact_critical_phrases)) * 100
                total_exact_preservation_score += exact_preservation_pct
                
                print(f"   EXACTLY preserved phrases ({len(exactly_preserved)}/{len(exact_critical_phrases)}): {exactly_preserved}")
                print(f"   Missing exact phrases: {missing_phrases}")
                print(f"   EXACT preservation score: {exact_preservation_pct:.1f}%")
            
            # Overall assessment
            print("\nOVERALL ASSESSMENT:")
            print("=" * 50)
            
            avg_exact_preservation = total_exact_preservation_score / len(subqueries) if subqueries else 0
            
            print(f"Phrases GPT-4o identified: {len(copied_phrases)}")
            print(f"Average EXACT phrase preservation: {avg_exact_preservation:.1f}%")
            print(f"Juridical focus: {'Good' if any('skattepligt' in sq.get('emneområde', '').lower() or 'beskatning' in sq.get('emneområde', '').lower() for sq in subqueries) else 'Needs improvement'}")
            print(f"Technical complexity: {'Simple' if len(prompt) < 3000 else 'Complex'}")
            print(f"Cost efficiency: ${llm_response.cost:.4f}")
            
            # Success assessment
            if avg_exact_preservation >= 75:
                print("SUCCESS STATUS: EXCELLENT - Target 75%+ achieved with exact copying!")
            elif avg_exact_preservation >= 60:
                print("SUCCESS STATUS: GOOD - Close to target with exact copying")
            elif avg_exact_preservation >= 45:
                print("SUCCESS STATUS: IMPROVED - Better than previous, exact copying working partially")
            else:
                print("SUCCESS STATUS: FAILED - Exact copying instructions not followed properly")
            
            # Check if copying instructions were followed
            copying_followed = len(copied_phrases) > 5 and avg_exact_preservation > 40
            print(f"Copying instructions followed: {'Yes' if copying_followed else 'No'}")
            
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
    test_explicit_prompt() 