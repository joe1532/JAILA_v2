#!/usr/bin/env python3
"""
Konceptuel design: Selvvedligeholdende Legal Term Mapping
"""

import json
from typing import Dict, List, Set
from datetime import datetime
import re

class AdaptiveLegalMapping:
    """Selvvedligeholdende Legal Term Mapping system"""
    
    def __init__(self):
        # Core mappings (expert-validated, høj tillid)
        self.core_mappings = {
            'personalegoder': ['§ 16', '§16'],
            'skattefritagelse': ['§ 7', '§7'],
            'rejseudgifter': ['§ 5', '§5', '§ 9A', '§9A'],
            # ... eksisterende mappings
        }
        
        # Discovered mappings (auto-generated, lavere tillid)
        self.discovered_mappings = {}
        
        # Analytics data
        self.query_analytics = []
        self.failed_queries = []
        
    def get_mappings(self, term: str, confidence_threshold: float = 0.8) -> List[str]:
        """Get mappings med confidence-baseret filtering"""
        
        # Check core mappings først (høj tillid)
        if term in self.core_mappings:
            return self.core_mappings[term]
        
        # Check discovered mappings med confidence threshold
        if term in self.discovered_mappings:
            mapping_data = self.discovered_mappings[term]
            if mapping_data['confidence'] >= confidence_threshold:
                return mapping_data['paragraphs']
        
        return []
    
    def learn_from_query(self, query: str, found_paragraphs: List[str], success: bool):
        """Lær fra bruger queries"""
        
        # Log query for analytics
        self.query_analytics.append({
            'query': query,
            'paragraphs': found_paragraphs,
            'success': success,
            'timestamp': datetime.now()
        })
        
        if not success:
            self.failed_queries.append(query)
        
        # Extract potential new terms
        potential_terms = self._extract_legal_terms(query)
        
        for term in potential_terms:
            if term not in self.core_mappings and found_paragraphs:
                self._update_discovered_mapping(term, found_paragraphs)
    
    def _extract_legal_terms(self, query: str) -> Set[str]:
        """Extract potentielle juridiske termer fra query"""
        
        # Legal term patterns
        legal_patterns = [
            r'\b([a-zæøå]+(?:udgift|indkomst|fradrag|goder|bil|bolig|leje))\b',
            r'\b([a-zæøå]*skat[a-zæøå]*)\b',
            r'\b([a-zæøå]*pligt[a-zæøå]*)\b',
            # ... flere patterns
        ]
        
        terms = set()
        query_lower = query.lower()
        
        for pattern in legal_patterns:
            matches = re.findall(pattern, query_lower)
            terms.update(matches)
        
        return terms
    
    def _update_discovered_mapping(self, term: str, paragraphs: List[str]):
        """Opdater discovered mappings med confidence scoring"""
        
        if term not in self.discovered_mappings:
            self.discovered_mappings[term] = {
                'paragraphs': paragraphs,
                'count': 1,
                'confidence': 0.3  # Start med lav confidence
            }
        else:
            # Øg confidence hvis samme mapping ses igen
            existing = self.discovered_mappings[term]
            if set(existing['paragraphs']) == set(paragraphs):
                existing['count'] += 1
                existing['confidence'] = min(0.9, existing['confidence'] + 0.1)
    
    def get_mapping_suggestions(self) -> Dict:
        """Get forslag til nye mappings til review"""
        
        suggestions = {}
        
        for term, data in self.discovered_mappings.items():
            if data['confidence'] >= 0.5 and data['count'] >= 3:
                suggestions[term] = {
                    'paragraphs': data['paragraphs'],
                    'confidence': data['confidence'],
                    'occurrences': data['count'],
                    'suggested_action': 'promote_to_core' if data['confidence'] >= 0.8 else 'needs_review'
                }
        
        return suggestions
    
    def export_analytics(self) -> Dict:
        """Export analytics data for review"""
        
        return {
            'total_queries': len(self.query_analytics),
            'failed_queries': len(self.failed_queries),
            'discovered_terms': len(self.discovered_mappings),
            'high_confidence_discoveries': len([
                t for t, d in self.discovered_mappings.items() 
                if d['confidence'] >= 0.8
            ]),
            'mapping_suggestions': self.get_mapping_suggestions()
        }

# Demo usage
def demo_adaptive_mapping():
    """Demo af selvvedligeholdende mapping"""
    
    mapping = AdaptiveLegalMapping()
    
    # Simulate user queries
    test_scenarios = [
        ("hvad med firmabiler?", ["§ 16"], True),
        ("firmabiler og beskatning", ["§ 16"], True),
        ("regler om firmabiler", ["§ 16"], True),
        ("lønseddel fradrag", ["§ 9C"], True),
        ("what about lønseddel?", [], False),
    ]
    
    print("🤖 ADAPTIVE LEGAL MAPPING DEMO")
    print("=" * 50)
    
    for query, paragraphs, success in test_scenarios:
        mapping.learn_from_query(query, paragraphs, success)
        print(f"📝 Learned from: '{query}' → {paragraphs} ({'✅' if success else '❌'})")
    
    # Show discovered mappings
    print(f"\n📊 ANALYTICS:")
    analytics = mapping.export_analytics()
    for key, value in analytics.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    demo_adaptive_mapping() 