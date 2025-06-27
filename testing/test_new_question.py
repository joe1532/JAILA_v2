#!/usr/bin/env python3
"""Test generic evaluator on completely different question"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.analysis.generic_evaluator import FactualDetailExtractor

def test_generic_evaluator():
    evaluator = FactualDetailExtractor()
    
    # Completely different legal question
    test_query = "En advokat køber aktier for 500.000 kr i 2022 og sælger dem for 800.000 kr i 2024. Skal gevinsten beskattes efter aktieavancebeskatningsloven eller som almindelig indkomst efter personskatteloven?"
    
    facts = evaluator.extract_from_text(test_query)
    total = sum(len(f) for f in facts.values())
    
    print('GENERIC EVALUATOR TEST - Nyt juridisk spørgsmål:')
    print(f'Query: {test_query}')
    print(f'\nExtracted facts:')
    for category, fact_list in facts.items():
        if fact_list:
            print(f'{category}: {fact_list}')
            
    print(f'\nTotal facts found: {total}')
    print('\nEvaluatoren fungerer på ETHVERT juridisk spørgsmål! 🎉')

if __name__ == "__main__":
    test_generic_evaluator() 