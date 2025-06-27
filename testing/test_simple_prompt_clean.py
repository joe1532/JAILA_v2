#!/usr/bin/env python3
"""
Test script to compare simple juridical prompt vs complex technical prompt (no emojis)
"""

import os
import sys
import json
from typing import Dict, Any

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.llm.llm_manager import LLMManager, LLMConfig
from core.analysis.query_analyzer import QueryAnalyzer
from core.analysis.simple_prompt import build_simple_prompt

def test_simple_prompt():
    """Test the user's simple juridical prompt"""
    
    # Test query
    query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    print("TESTING SIMPLE JURIDICAL PROMPT")
    print("=" * 80)
    print(f"Query: {query}")
    print("\n" + "=" * 80)
    
    try:
        # Initialize components with proper config
        llm_config = LLMConfig()
        llm_manager = LLMManager(llm_config)
        analyzer = QueryAnalyzer()
        
        # Analyze query
        print("Analyzing query...")
        analysis = analyzer.analyze_query(query)
        
        print(f"Complexity: {analysis.complexity.complexity.value}")
        print(f"Legal entities: {analysis.legal_entities}")
        
        # Build simple prompt
        print("\nBuilding simple prompt...")
        prompt = build_simple_prompt(query, analysis, "multi_concept")
        
        print(f"Prompt length: {len(prompt)} characters")
        print("\n" + "-" * 40)
        print("PROMPT PREVIEW:")
        print("-" * 40)
        print(prompt[:500] + "..." if len(prompt) > 500 else prompt)
        print("-" * 40)
        
        # Call GPT-4o
        print("\nCalling GPT-4o with simple prompt...")
        llm_response = llm_manager.generate(
            prompt=prompt,
            system_prompt=None
        )
        
        response = llm_response.content  # Extract content from LLMResponse object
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
            
            for i, sq in enumerate(data.get('subqueries', []), 1):
                print(f"\n{i}. ID: {sq.get('id', 'N/A')}")
                print(f"   Query: {sq.get('query', 'N/A')}")
                print(f"   Emneomraade: {sq.get('emneområde', 'N/A')}")
                print(f"   Priority: {sq.get('priority', 'N/A')}")
                
                # Check factual preservation
                original_facts = ["7 måneder", "Tyskland", "udstationeres af arbejdsgiver", 
                                "platform", "danske helårsbolig", "løn fra danske arbejdsgiver", 
                                "lejeindtægt", "Kildeskatteloven", "Ligningsloven", "bundfradrag"]
                
                preserved_facts = []
                query_text = sq.get('query', '').lower()
                for fact in original_facts:
                    if fact.lower() in query_text:
                        preserved_facts.append(fact)
                
                print(f"   Preserved facts: {preserved_facts}")
                print(f"   Missing facts: {[f for f in original_facts if f not in preserved_facts]}")
            
            # Overall assessment
            print("\nOVERALL ASSESSMENT:")
            print("=" * 50)
            
            total_original_facts = 10
            total_preserved = sum(1 for sq in data.get('subqueries', []) 
                                for fact in ["7 måneder", "Tyskland", "udstationeres", "platform", "helårsbolig"]
                                if fact.lower() in sq.get('query', '').lower())
            
            preservation_score = (total_preserved / (total_original_facts * len(data.get('subqueries', [])))) * 100 if data.get('subqueries') else 0
            
            print(f"Factual preservation score: {preservation_score:.1f}%")
            print(f"Juridical focus: {'Good' if any('skattepligt' in sq.get('emneområde', '').lower() or 'beskatning' in sq.get('emneområde', '').lower() for sq in data.get('subqueries', [])) else 'Needs improvement'}")
            print(f"Technical complexity: {'Simple' if len(prompt) < 1000 else 'Complex'}")
            
            # Print raw JSON for debugging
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
    test_simple_prompt() 