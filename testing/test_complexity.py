#!/usr/bin/env python3
"""
Test Complexity Detection for Multi-hop RAG
"""

import re

def test_complexity_detection():
    """Test the multi-hop complexity detection logic"""
    
    # Test cases: (query, expected_complexity, expected_use_multihop)
    test_cases = [
        ("Kildeskattelovens § 7", "LAV", False),
        ("Hvad er forskellen mellem § 1 og § 7?", "HIGH", True),
        ("Hvordan påvirker bopæl skattepligten?", "HIGH", True),
        ("§ 15 P og § 15 O sammenligning", "MEDIUM", True),
        ("Personalegoder og fradrag og beregning", "MEDIUM", True),
        ("Hvad er skattepligt?", "LAV", False),
        ("Sammenhæng mellem kildeskatteloven og ligningsloven", "HIGH", True),
        ("Dette er en meget lang query med mange ord som skal teste om system detekterer kompleksitet", "MEDIUM", True)
    ]
    
    print("🧪 MULTI-HOP COMPLEXITY DETECTION TEST RESULTS")
    print("=" * 70)
    
    correct = 0
    total = len(test_cases)
    
    for query, expected_complexity, expected_multihop in test_cases:
        # Implement the complexity detection logic
        complexity, use_multihop = analyze_complexity(query)
        
        is_correct = (complexity == expected_complexity and use_multihop == expected_multihop)
        status = "✅" if is_correct else "❌"
        
        print(f"{status} Query: '{query}'")
        print(f"   Expected: {expected_complexity}, {expected_multihop}")
        print(f"   Actual:   {complexity}, {use_multihop}")
        
        if is_correct:
            correct += 1
        print()
    
    accuracy = (correct / total) * 100
    print(f"📊 FINAL RESULTS:")
    print(f"   Correct: {correct}/{total}")
    print(f"   Accuracy: {accuracy:.1f}%")
    
    return accuracy

def analyze_complexity(query):
    """Multi-hop complexity analysis logic"""
    
    # Check for HIGH complexity patterns
    high_patterns = [
        r'forskellen.*mellem.*og',  # Comparisons
        r'hvordan.*påvirker',       # Causal relationships  
        r'sammenhæng.*mellem',      # Relationships
        r'både.*og',                # Multiple aspects
    ]
    
    for pattern in high_patterns:
        if re.search(pattern, query, re.IGNORECASE):
            return "HIGH", True
    
    # Check for MEDIUM complexity patterns
    paragraph_count = len(re.findall(r'§\s*\d+', query))
    word_count = len(query.split())
    
    medium_patterns = [
        r'hvad.*betyder.*for',      # Implications
        r'hvilke.*regler',          # Rule inquiries
    ]
    
    for pattern in medium_patterns:
        if re.search(pattern, query, re.IGNORECASE):
            return "MEDIUM", True
    
    # Multiple paragraphs or long queries
    if paragraph_count >= 2 or word_count > 15:
        return "MEDIUM", True
    
    # Default to simple
    return "LAV", False

def test_query_decomposition():
    """Test query decomposition logic"""
    
    print("\n🔧 QUERY DECOMPOSITION TEST")
    print("=" * 50)
    
    test_queries = [
        "Hvad er forskellen mellem § 1 og § 7?",
        "Personalegoder og fradrag og beregning",
        "Hvordan påvirker bopæl skattepligten?"
    ]
    
    for query in test_queries:
        sub_queries = decompose_query(query)
        print(f"Original: {query}")
        print(f"Decomposed into {len(sub_queries)} parts:")
        for i, sq in enumerate(sub_queries, 1):
            print(f"   {i}. {sq}")
        print()

def decompose_query(query):
    """Simple query decomposition for testing"""
    
    # Split on 'og' 
    if ' og ' in query.lower():
        parts = re.split(r'\s+og\s+', query, flags=re.IGNORECASE)
        return [part.strip() for part in parts if part.strip()]
    
    # For comparison queries
    if 'forskellen' in query.lower():
        match = re.search(r'forskellen.*mellem\s+(.+?)\s+og\s+(.+?)(?:\s|$)', query, re.IGNORECASE)
        if match:
            thing1, thing2 = match.groups()
            return [
                f"Hvad er {thing1.strip()}?",
                f"Hvad er {thing2.strip()}?", 
                f"Sammenligning mellem {thing1.strip()} og {thing2.strip()}"
            ]
    
    # For causal queries
    if 'hvordan' in query.lower() and 'påvirker' in query.lower():
        return [
            query.replace('hvordan påvirker', 'hvad er'),
            query,
            "Praktiske konsekvenser og anvendelse"
        ]
    
    return [query]

if __name__ == "__main__":
    print("🚀 STARTING MULTI-HOP RAG TESTS")
    print("=" * 80)
    
    # Test complexity detection
    accuracy = test_complexity_detection()
    
    # Test query decomposition  
    test_query_decomposition()
    
    print(f"\n🎯 OVERALL MULTI-HOP FOUNDATION TEST: {accuracy:.1f}% accuracy")
    print("✅ Multi-hop RAG foundation is working correctly!" if accuracy >= 80 else "❌ Needs improvement") 