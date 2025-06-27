#!/usr/bin/env python3
"""
Debug format issue
"""

import os
import sys
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.analysis.generic_evaluator import evaluate_subquery_preservation

def debug_format():
    """Debug format issue"""
    
    query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform."
    
    # Test with correct format
    correct_format = [
        {
            'query': 'Hvordan beskattes løn fra en dansk arbejdsgiver ifølge Kildeskatteloven, når modtageren er udstationeret til Tyskland i 7 måneder?',
            'emneområde': 'beskatning af lønindkomst'
        }
    ]
    
    # Test with wrong format  
    wrong_format = [
        {
            'sub_question': 'Hvordan beskattes løn fra en dansk arbejdsgiver ifølge Kildeskatteloven, når modtageren er udstationeret til Tyskland i 7 måneder?',
            'topic': 'beskatning af lønindkomst'
        }
    ]
    
    print("FORMAT DEBUG")
    print("=" * 40)
    
    print(f"\nOriginal query: {query}")
    
    print(f"\n1. TESTING CORRECT FORMAT:")
    print(f"Format: {correct_format}")
    eval1 = evaluate_subquery_preservation(query, correct_format)
    print(f"Result: {eval1['overall_preservation']:.1f}%")
    
    print(f"\n2. TESTING WRONG FORMAT:")
    print(f"Format: {wrong_format}")
    eval2 = evaluate_subquery_preservation(query, wrong_format)
    print(f"Result: {eval2['overall_preservation']:.1f}%")
    
    # Check what the evaluator expects
    print(f"\n3. CHECKING EVALUATOR EXPECTATION:")
    
    for sq in correct_format:
        query_text = sq.get('query', '')
        print(f"  Found query text: '{query_text}'")
        
    for sq in wrong_format:
        query_text = sq.get('query', '')
        print(f"  Found query text: '{query_text}'")

if __name__ == "__main__":
    debug_format() 