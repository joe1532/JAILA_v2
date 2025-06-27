#!/usr/bin/env python3
"""
Debug evaluator logic
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.analysis.generic_evaluator import FactualDetailExtractor

def debug_evaluator_logic():
    """Debug evaluator step by step"""
    
    # Full original query
    original = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    # Test subquery
    subquery = "Hvordan beskattes løn når en person udstationeres af sin arbejdsgiver til Tyskland i 7 måneder?"
    
    evaluator = FactualDetailExtractor()
    
    print("DEBUG EVALUATOR LOGIC")
    print("=" * 60)
    
    print(f"\nORIGINAL QUERY:")
    print(f"{original}")
    
    print(f"\nSUBQUERY:")
    print(f"{subquery}")
    
    # Extract facts from both
    print(f"\n1. EXTRACTING FACTS FROM ORIGINAL:")
    print("-" * 40)
    original_facts = evaluator.extract_from_text(original)
    
    for category, facts in original_facts.items():
        if facts:
            print(f"{category}: {facts}")
    
    print(f"\n2. EXTRACTING FACTS FROM SUBQUERY:")
    print("-" * 40)
    subquery_facts = evaluator.extract_from_text(subquery)
    
    for category, facts in subquery_facts.items():
        if facts:
            print(f"{category}: {facts}")
    
    # Test matching logic manually
    print(f"\n3. TESTING FACT MATCHING:")
    print("-" * 40)
    
    # Check specific examples
    test_pairs = [
        ("7 måneder", ["7 måneder", "måneder"]),
        ("Tyskland", ["Tyskland", "tyskland"]),
        ("udstationeres", ["udstationere", "udstationer"]),
        ("arbejdsgiver", ["arbejdsgiver", "arbejdsgivere"])
    ]
    
    for original_fact, test_subquery_facts in test_pairs:
        print(f"\nTesting '{original_fact}':")
        for test_fact in test_subquery_facts:
            match = evaluator._facts_match(original_fact, test_fact)
            print(f"  vs '{test_fact}': {match}")
    
    # Full calculation
    print(f"\n4. FULL PRESERVATION CALCULATION:")
    print("-" * 40)
    
    score, details = evaluator.calculate_preservation_score(original, subquery)
    
    print(f"Overall score: {score:.1f}%")
    
    for category, cat_details in details.items():
        if cat_details['original_count'] > 0:
            print(f"\n{category}:")
            print(f"  Original facts: {cat_details['original_facts']}")
            print(f"  Preserved facts: {cat_details['preserved_facts']}")
            print(f"  Score: {cat_details['score']:.1f}%")

if __name__ == "__main__":
    debug_evaluator_logic() 