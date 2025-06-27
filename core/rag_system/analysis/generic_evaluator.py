#!/usr/bin/env python3
"""
Generic factual preservation evaluator - works for ANY legal question
"""

import re
from typing import List, Dict, Set, Tuple

class FactualDetailExtractor:
    """Extract factual details from any legal question without hardcoding"""
    
    def __init__(self):
        # Patterns for different types of factual details
        self.patterns = {
            'tidsperioder': [
                r'\b\d+\s+måneder?\b',
                r'\b\d+\s+år\b', 
                r'\b\d+\s+dage?\b',
                r'\b\d+\s+uger?\b',
                r'\d{4}',  # years
                r'januar|februar|marts|april|maj|juni|juli|august|september|oktober|november|december',
                r'periode[n]?',
                r'tidspunkt',
                r'fra.*til',
                r'i\s+samme\s+periode'
            ],
            'geografiske': [
                r'\b[A-Z][a-zæøå]+\b(?=.*land)',  # Country names ending in 'land'
                r'\bDanmark\b',
                r'\bdansk[e]?\b',
                r'\budlandet\b',
                r'\bfremmed\s+stat\b',
                r'\bEU\b',
                r'\bEØS\b',
                r'[A-Z][a-zæøå]+(?:\s+[A-Z][a-zæøå]+)?(?=\s+(?:i|til|fra))',  # Place names before prepositions
            ],
            'ansættelsesrelationer': [
                r'arbejdsgiver[en]?[s]?',
                r'udstationer[es]*',
                r'ansæt[te]*[ls]*',
                r'medarbejder[e]?[n]?[s]?',
                r'personale[t]?',
                r'løn(?:modtager)?[en]?[s]?'
            ],
            'teknologi_platforme': [
                r'platform[e]?[n]?[s]?',
                r'digital[e]?',
                r'online',
                r'internet',
                r'app[en]?',
                r'system[er]?[ne]?[t]?',
                r'software'
            ],
            'ejendomme': [
                r'helårsbolig[en]?',
                r'fritidsbolig[en]?',
                r'ejendom[me]?[n]?[s]?',
                r'bolig[en]?[er]?',
                r'hus[et]?[e]?',
                r'lejlighed[en]?[er]?',
                r'grund[en]?[e]?'
            ],
            'indkomsttyper': [
                r'løn[nen]?[s]?',
                r'honorar[er]?[et]?',
                r'lejeindtægt[er]?[en]?',
                r'pension[en]?[s]?',
                r'indtægt[er]?[en]?',
                r'indkomst[en]?[er]?',
                r'udbetaling[er]?[en]?'
            ],
            'juridiske_referencer': [
                r'[A-ZÆØÅ][a-zæøå]+loven',  # Laws ending in 'loven'
                r'§\s*\d+[a-z]?',
                r'paragraf[fer]?[en]?',
                r'stk\.\s*\d+',
                r'nr\.\s*\d+',
                r'lov[en]?[s]?\s+nr\.\s*\d+',
                r'bekendtgørelse[n]?[s]?',
                r'cirkulære[t]?[s]?'
            ],
            'beløb_procenter': [
                r'\d+(?:\.\d+)?\s*(?:kr\.?|kroner?|DKK)',
                r'\d+(?:,\d+)?\s*(?:%|procent)',
                r'\d+(?:\.\d+)?\s*(?:mio\.?|millioner?)',
                r'beløb[et]?[s]?',
                r'sats[en]?[er]?',
                r'grænse[n]?[r]?'
            ],
            'skattebegreber': [
                r'skattepligt[ig]?[e]?',
                r'fradrag[et]?[s]?',
                r'bundfradrag[et]?[s]?',
                r'beskatning[en]?[s]?',
                r'skat[ten]?[s]?',
                r'afgift[er]?[en]?[s]?',
                r'moms[en]?[s]?'
            ]
        }
    
    def extract_from_text(self, text: str) -> Dict[str, List[str]]:
        """Extract all factual details from text"""
        extracted = {}
        
        for category, patterns in self.patterns.items():
            found_facts = set()
            
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    found_facts.add(match.group().strip())
            
            # Also look for specific phrases manually (noun phrases, etc.)
            if category == 'ansættelsesrelationer':
                # Find longer employment-related phrases
                employment_phrases = re.findall(
                    r'(?:udstationer[es]*\s+af\s+(?:sin\s+)?arbejdsgiver[en]?[s]?)|(?:dansk[e]?\s+arbejdsgiver[en]?[s]?)',
                    text, re.IGNORECASE
                )
                found_facts.update(employment_phrases)
            
            if category == 'ejendomme':
                # Find longer property-related phrases  
                property_phrases = re.findall(
                    r'(?:dansk[e]?\s+helårsbolig[en]?)|(?:ejendom[me]?[n]?\s+i\s+Danmark)',
                    text, re.IGNORECASE
                )
                found_facts.update(property_phrases)
            
            if category == 'indkomsttyper':
                # Find longer income-related phrases
                income_phrases = re.findall(
                    r'(?:løn\s+fra\s+(?:den\s+)?dansk[e]?\s+arbejdsgiver[en]?[s]?)|(?:lejeindtægt[er]?\s+fra\s+bolig[en]?)',
                    text, re.IGNORECASE
                )
                found_facts.update(income_phrases)
            
            extracted[category] = list(found_facts) if found_facts else []
        
        return extracted
    
    def calculate_preservation_score(self, original_text: str, subquery_text: str) -> Tuple[float, Dict]:
        """Calculate how well factual details are preserved"""
        original_facts = self.extract_from_text(original_text)
        subquery_facts = self.extract_from_text(subquery_text)
        
        total_original = sum(len(facts) for facts in original_facts.values())
        total_preserved = 0
        preservation_details = {}
        
        for category, orig_facts in original_facts.items():
            if not orig_facts:
                continue
                
            preserved_count = 0
            sub_facts = subquery_facts.get(category, [])
            
            for orig_fact in orig_facts:
                # Check if this fact (or similar) appears in subquery
                fact_preserved = any(
                    self._facts_match(orig_fact, sub_fact) 
                    for sub_fact in sub_facts
                )
                if fact_preserved:
                    preserved_count += 1
            
            category_score = (preserved_count / len(orig_facts)) * 100 if orig_facts else 0
            preservation_details[category] = {
                'original_count': len(orig_facts),
                'preserved_count': preserved_count,
                'score': category_score,
                'original_facts': orig_facts,
                'preserved_facts': [sf for sf in sub_facts if any(self._facts_match(of, sf) for of in orig_facts)]
            }
            
            total_preserved += preserved_count
        
        overall_score = (total_preserved / total_original) * 100 if total_original > 0 else 0
        
        return overall_score, preservation_details
    
    def _facts_match(self, fact1: str, fact2: str) -> bool:
        """Check if two facts match (flexible matching)"""
        f1 = fact1.lower().strip()
        f2 = fact2.lower().strip()
        
        # Exact match
        if f1 == f2:
            return True
        
        # One contains the other (for longer phrases)
        if f1 in f2 or f2 in f1:
            return True
        
        # Fuzzy matching for similar terms
        if self._similar_terms(f1, f2):
            return True
        
        return False
    
    def _similar_terms(self, term1: str, term2: str) -> bool:
        """Check if terms are similar enough"""
        # Remove common suffixes/variations
        t1 = re.sub(r'[es]?[n]?[s]?$', '', term1)
        t2 = re.sub(r'[es]?[n]?[s]?$', '', term2)
        
        return t1 == t2

def evaluate_subquery_preservation(original_query: str, subqueries: List[Dict]) -> Dict:
    """Evaluate preservation across all subqueries"""
    evaluator = FactualDetailExtractor()
    
    # Extract all facts from original
    original_facts = evaluator.extract_from_text(original_query)
    total_original_facts = sum(len(facts) for facts in original_facts.values())
    
    results = {
        'original_facts': original_facts,
        'total_original_facts': total_original_facts,
        'subquery_results': [],
        'overall_preservation': 0.0
    }
    
    total_preservation_score = 0
    
    for sq in subqueries:
        query_text = sq.get('query', '')
        score, details = evaluator.calculate_preservation_score(original_query, query_text)
        
        results['subquery_results'].append({
            'subquery': sq,
            'preservation_score': score,
            'preservation_details': details
        })
        
        total_preservation_score += score
    
    results['overall_preservation'] = total_preservation_score / len(subqueries) if subqueries else 0
    
    return results 