#!/usr/bin/env python3
"""
Demo: Legal Term Mapping i praksis
"""

from core.retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2

def demo_legal_term_mapping():
    """Demonstrer hvordan Legal Term Mapping virker"""
    print("🎯 LEGAL TERM MAPPING DEMO")
    print("=" * 60)
    
    retriever = EnhancedGraphRetrieverV2()
    
    # Test forskellige juridiske termer
    test_queries = [
        "Hvad er reglerne om personalegoder?",
        "Jeg vil vide om skattefritagelse",
        "Kan du hjælpe mig med rejseudgifter?",
        "Fortæl mig om firmabil regler",
        "Hvad med interesseforbindelse?",
        "Regler om fremleje og værelsesudleje?"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{i}️⃣ TEST QUERY: '{query}'")
        print("-" * 50)
        
        # Detect entities (inkluderer legal term mapping)
        detected_entities = retriever._detect_target_entities(query)
        
        print(f"🎯 Detected entities: {detected_entities}")
        
        # Vis hvilke juridiske termer der blev fundet
        query_lower = query.lower()
        legal_terms_found = []
        
        legal_term_mapping = {
            'interesseforbindelse': ['§ 2', '§2'],
            'personalegoder': ['§ 16', '§16'],
            'rejseudgifter': ['§ 5', '§5', '§ 9A', '§9A'],
            'befordringsfradrag': ['§ 9C', '§9C'],
            'fremleje': ['§ 15P', '§15P'],
            'værelsesudleje': ['§ 15P', '§15P'],
            'firmabil': ['§ 16', '§16'],
            'fri bil': ['§ 16', '§16'],
            'bundgrænse': ['§ 15Q', '§15Q'],
            'lejeindtægt': ['§ 15P', '§15P', '§ 15Q', '§15Q'],
            'skattepligt': ['§ 1', '§1', '§ 2', '§2', '§ 7', '§7'],
            'skattefritagelse': ['§ 7', '§7'],
            'kilder': ['§ 1', '§1', '§ 2', '§2']
        }
        
        for term, mapped_entities in legal_term_mapping.items():
            if term in query_lower:
                legal_terms_found.append((term, mapped_entities))
        
        if legal_terms_found:
            print("📚 Legal terms detected:")
            for term, entities in legal_terms_found:
                print(f"   '{term}' → {entities}")
        else:
            print("📚 No legal terms detected (would use regex entity detection)")
        
        # Vis fordelen
        if detected_entities:
            print(f"✅ RESULT: Automatisk søgning i {len(detected_entities)} paragraffer")
        else:
            print("⚠️ RESULT: Ingen specifikke paragraffer detected")

if __name__ == "__main__":
    demo_legal_term_mapping() 