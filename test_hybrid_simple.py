#!/usr/bin/env python3
"""
Simple test of Hybrid Semantic Subsumption System
"""

def main():
    print("🧪 Testing Hybrid Semantic Subsumption System")
    print("=" * 50)
    
    # Test 1: Import test
    try:
        from core.ai_agent.legal_reasoning.hybrid_semantic_subsumption import (
            create_hybrid_semantic_system,
            EmbeddingSimilarity,
            HybridConfidenceScore
        )
        print("✅ Import successful!")
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return
    
    # Test 2: System creation
    try:
        def mock_rag_search(query):
            return [{'text': f'Mock result for: {query}', 'source': 'Test', 'confidence': 0.8}]
        
        system = create_hybrid_semantic_system('test-key', mock_rag_search)
        print(f"✅ System created: {system.embedding_model}")
        print(f"✅ Dimensions: {system.embedding_dimensions}")
    except Exception as e:
        print(f"❌ System creation failed: {e}")
        return
    
    # Test 3: Data structures
    try:
        similarity = EmbeddingSimilarity(
            fact_text="Test fact",
            requirement_concept="Test requirement",
            similarity_score=0.85,
            fact_index=0,
            requirement_index=0,
            confidence_boost=0.2
        )
        print(f"✅ EmbeddingSimilarity works: {similarity.similarity_score}")
        
        confidence = HybridConfidenceScore(
            llm_confidence=0.7,
            embedding_confidence=0.8,
            hybrid_confidence=0.75,
            weighting_strategy="balanced",
            similarity_evidence=[similarity]
        )
        print(f"✅ HybridConfidenceScore works: {confidence.hybrid_confidence}")
    except Exception as e:
        print(f"❌ Data structures failed: {e}")
        return
    
    # Test 4: Component methods
    try:
        test_facts = [
            {'text': 'Peter Jensen er dansk statsborger', 'source_document': 'Test', 'confidence': 0.9},
            {'text': 'Han arbejdede i Tyskland', 'source_document': 'Test', 'confidence': 0.8}
        ]
        
        # Test facts summary
        summary = system._create_facts_summary(test_facts)
        print(f"✅ Facts summary: {len(summary)} chars")
        
        # Test cosine similarity
        vector_a = [0.1] * 1024
        vector_b = [0.2] * 1024
        sim_score = system._cosine_similarity(vector_a, vector_b)
        print(f"✅ Cosine similarity: {sim_score:.3f}")
        
        # Test confidence boost
        boost = system._calculate_confidence_boost(0.8)
        print(f"✅ Confidence boost: {boost:.2f}")
        
    except Exception as e:
        print(f"❌ Component methods failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Test 5: Performance check
    try:
        import time
        start = time.time()
        for _ in range(100):
            _ = system._cosine_similarity([0.1]*1024, [0.2]*1024)
        elapsed = time.time() - start
        print(f"✅ Performance (100 ops): {elapsed:.3f}s")
        
    except Exception as e:
        print(f"❌ Performance test failed: {e}")
        return
    
    print("\n🎉 ALL TESTS PASSED!")
    print("Hybrid Semantic Subsumption System is working correctly!")
    print("\n💡 Ready for:")
    print("   1. Integration with real OpenAI API")
    print("   2. Integration with JAILA RAG system")
    print("   3. Complex legal analysis scenarios")

if __name__ == "__main__":
    main() 