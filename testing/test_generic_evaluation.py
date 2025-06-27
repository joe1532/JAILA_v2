#!/usr/bin/env python3
"""
Test with PROPER generic evaluation - NO hardcoding!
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
from core.analysis.generic_evaluator import evaluate_subquery_preservation, FactualDetailExtractor

def test_with_proper_evaluation():
    """Test hybrid prompt with PROPER generic evaluation"""
    
    # Test query
    query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    print("TESTING WITH PROPER GENERIC EVALUATION")
    print("No hardcoded facts - Dynamic extraction from original question")
    print("=" * 80)
    print(f"Query: {query}")
    print("\n" + "=" * 80)
    
    try:
        # Initialize components
        llm_config = LLMConfig()
        llm_manager = LLMManager(llm_config)
        analyzer = QueryAnalyzer()
        evaluator = FactualDetailExtractor()
        
        # First, show what facts the evaluator finds in the original
        print("EXTRACTING FACTS FROM ORIGINAL QUESTION:")
        print("-" * 50)
        original_facts = evaluator.extract_from_text(query)
        
        total_facts = 0
        for category, facts in original_facts.items():
            if facts:
                print(f"{category}: {facts}")
                total_facts += len(facts)
        
        print(f"\nTotal facts found in original: {total_facts}")
        
        # Analyze query
        print(f"\nAnalyzing query...")
        analysis = analyzer.analyze_query(query)
        
        # Build hybrid prompt (our current best)
        print("\nBuilding hybrid prompt...")
        prompt = build_hybrid_prompt(query, analysis, "multi_concept")
        
        # Call GPT-4o
        print(f"\nCalling GPT-4o...")
        llm_response = llm_manager.generate(
            prompt=prompt,
            system_prompt=None
        )
        
        response = llm_response.content
        print(f"Response received, Cost: ${llm_response.cost:.4f}")
        
        # Parse response
        try:
            clean_response = response
            if "```json" in response:
                clean_response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                clean_response = response.split("```")[1].split("```")[0]
                
            data = json.loads(clean_response.strip())
            
            subqueries = data.get('subqueries', [])
            print(f"\nGenerated {len(subqueries)} subqueries")
            
            # PROPER EVALUATION using generic evaluator
            print(f"\nPROPER GENERIC EVALUATION:")
            print("=" * 50)
            
            evaluation_results = evaluate_subquery_preservation(query, subqueries)
            
            print(f"Total facts in original: {evaluation_results['total_original_facts']}")
            print(f"Overall preservation score: {evaluation_results['overall_preservation']:.1f}%")
            
            print(f"\nDETAILED SUBQUERY ANALYSIS:")
            print("-" * 50)
            
            for i, result in enumerate(evaluation_results['subquery_results'], 1):
                sq = result['subquery']
                score = result['preservation_score']
                details = result['preservation_details']
                
                print(f"\n{i}. Query: {sq.get('query', 'N/A')}")
                print(f"   Emneomraade: {sq.get('emneområde', 'N/A')}")
                print(f"   Overall preservation: {score:.1f}%")
                
                print(f"   Category breakdown:")
                for category, cat_details in details.items():
                    if cat_details['original_count'] > 0:
                        print(f"     {category}: {cat_details['preserved_count']}/{cat_details['original_count']} ({cat_details['score']:.1f}%)")
                        if cat_details['preserved_facts']:
                            print(f"       Preserved: {cat_details['preserved_facts']}")
            
            # Category analysis across all subqueries
            print(f"\nCATEGORY ANALYSIS ACROSS ALL SUBQUERIES:")
            print("-" * 50)
            
            category_totals = {}
            for result in evaluation_results['subquery_results']:
                for category, cat_details in result['preservation_details'].items():
                    if category not in category_totals:
                        category_totals[category] = {
                            'total_original': cat_details['original_count'],
                            'total_preserved': 0,
                            'best_preservation': 0
                        }
                    category_totals[category]['total_preserved'] = max(
                        category_totals[category]['total_preserved'],
                        cat_details['preserved_count']
                    )
                    category_totals[category]['best_preservation'] = max(
                        category_totals[category]['best_preservation'],
                        cat_details['score']
                    )
            
            for category, totals in category_totals.items():
                if totals['total_original'] > 0:
                    print(f"{category}: {totals['total_preserved']}/{totals['total_original']} best preservation: {totals['best_preservation']:.1f}%")
            
            # Final assessment
            print(f"\nFINAL ASSESSMENT:")
            print("=" * 50)
            
            overall_score = evaluation_results['overall_preservation']
            
            if overall_score >= 75:
                print("RESULT: EXCELLENT - Target achieved!")
            elif overall_score >= 60:
                print("RESULT: GOOD - Close to target")
            elif overall_score >= 45:
                print("RESULT: ACCEPTABLE - Room for improvement")
            else:
                print("RESULT: NEEDS WORK - Significant improvement needed")
            
            print(f"Cost efficiency: ${llm_response.cost:.4f}")
            print(f"This evaluation is GENERIC and will work for ANY legal question!")
            
        except json.JSONDecodeError as e:
            print(f"JSON parsing failed: {e}")
            print(f"Raw response: {response[:500]}...")
            
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_with_proper_evaluation() 