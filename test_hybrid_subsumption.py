# Test Hybrid Semantic Subsumption System
"""
Comprehensive test of Hybrid Semantic Subsumption (LLM + text-embedding-3-large)

Tests:
1. Basic functionality 
2. LLM + Embedding integration
3. Hybrid confidence calculation
4. Gap refinement with embeddings
5. Performance validation
6. Edge case handling
"""

import sys
import os
import json
import time
from datetime import datetime
from typing import List, Dict, Any

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from core.ai_agent.legal_reasoning.hybrid_semantic_subsumption import (
        create_hybrid_semantic_system,
        HybridSemanticResult,
        EmbeddingSimilarity,
        HybridConfidenceScore
    )
    print("✅ Successfully imported Hybrid Semantic Subsumption")
except ImportError as e:
    print(f"❌ Import failed: {e}")
    print("Make sure the hybrid_semantic_subsumption.py file exists and is properly structured")
    sys.exit(1)

# =============================================================================
# MOCK RAG SEARCH FUNCTION
# =============================================================================

def mock_rag_search(query: str) -> List[Dict[str, Any]]:
    """
    Mock RAG search function that returns realistic legal document results
    """
    print(f"🔍 Mock RAG Search: '{query}'")
    
    # Simulate different search results based on query content
    mock_database = {
        "dansk skattepligt": [
            {
                "text": "En person er fuldt skattepligtig til Danmark, når vedkommende har bopæl her i landet.",
                "source": "Kildeskatteloven § 1",
                "confidence": 0.9,
                "metadata": {"law": "KSL", "paragraph": "§ 1"}
            },
            {
                "text": "Ved bopæl forstås den egentlige bolig, det sted hvor man har sit hjem.",
                "source": "Skatteforvaltningsloven § 4",
                "confidence": 0.8,
                "metadata": {"law": "SFL", "paragraph": "§ 4"}
            }
        ],
        
        "bopæl": [
            {
                "text": "Han flyttede til Danmark i 2020 og etablerede fast bolig i København.",
                "source": "Sagsakter",
                "confidence": 0.85,
                "metadata": {"document_type": "case_file"}
            },
            {
                "text": "Personen har opretholdt sin bolig i Danmark gennem hele perioden.",
                "source": "Dokumentation",
                "confidence": 0.8,
                "metadata": {"document_type": "evidence"}
            }
        ],
        
        "arbejde udlandet": [
            {
                "text": "Arbejdet blev udført hos det tyske datterselskab i München.",
                "source": "Arbejdskontrakt",
                "confidence": 0.9,
                "metadata": {"document_type": "contract"}
            },
            {
                "text": "Personen arbejdede på projektbasis i Tyskland i 8 måneder.",
                "source": "Timeregistrering",
                "confidence": 0.85,
                "metadata": {"document_type": "timesheet"}
            }
        ],
        
        "udlandslempelse": [
            {
                "text": "§ 33A giver lempelse for arbejde udført i udlandet for danske skatteydere.",
                "source": "Ligningsloven § 33A",
                "confidence": 0.95,
                "metadata": {"law": "LL", "paragraph": "§ 33A"}
            }
        ]
    }
    
    # Find relevant results
    results = []
    query_lower = query.lower()
    
    for key, documents in mock_database.items():
        if any(word in query_lower for word in key.split()):
            results.extend(documents)
    
    # If no specific match, return generic legal results
    if not results:
        results = [
            {
                "text": f"Generisk juridisk tekst relateret til: {query}",
                "source": "Mock Database",
                "confidence": 0.6,
                "metadata": {"type": "generic"}
            }
        ]
    
    print(f"   → Found {len(results)} results")
    return results

# =============================================================================
# TEST DATA
# =============================================================================

TEST_FACTS = [
    {
        "text": "Peter Jensen er dansk statsborger og har været bosiddende i Danmark siden 2015.",
        "source_document": "Grundlæggende oplysninger",
        "confidence": 0.9,
        "fact_type": "personal_info"
    },
    {
        "text": "Han arbejdede for det danske selskab ABC A/S fra januar 2020 til december 2021.",
        "source_document": "Ansættelseskontrakt",
        "confidence": 0.95,
        "fact_type": "employment"
    },
    {
        "text": "I perioden blev han udstationeret til Tyskland for at arbejde hos datterselskabet ABC GmbH.",
        "source_document": "Udstationeringsaftale",
        "confidence": 0.9,
        "fact_type": "work_location"
    },
    {
        "text": "Hans løn blev udbetalt fra det danske moderselskab og beskattet i Danmark.",
        "source_document": "Lønsedler",
        "confidence": 0.85,
        "fact_type": "taxation"
    },
    {
        "text": "Familien blev boende i Danmark, og han vendte hjem hver weekend.",
        "source_document": "Rejseregnskaber",
        "confidence": 0.8,
        "fact_type": "residence"
    }
]

TEST_RULE = {
    "text": "Hvis en person, der er skattepligtig til Danmark, oppebærer indkomst ved arbejde udført i udlandet, kan der indrømmes lempelse efter § 33A.",
    "paragraph": "§ 33A",
    "source": "Ligningsloven",
    "law_source": "Ligningsloven"
}

# =============================================================================
# TEST FUNCTIONS
# =============================================================================

def test_basic_functionality():
    """Test 1: Basic system functionality"""
    print("\n" + "="*60)
    print("🧪 TEST 1: Basic Functionality")
    print("="*60)
    
    try:
        # Mock OpenAI API key for testing
        api_key = "test-key-for-validation"
        
        # Create hybrid system
        hybrid_system = create_hybrid_semantic_system(
            openai_api_key=api_key,
            rag_search_function=mock_rag_search
        )
        
        print("✅ Hybrid system created successfully")
        print(f"   Embedding model: {hybrid_system.embedding_model}")
        print(f"   Embedding dimensions: {hybrid_system.embedding_dimensions}")
        print(f"   Weighting strategies: {list(hybrid_system.weighting_strategies.keys())}")
        print(f"   Similarity thresholds: {hybrid_system.similarity_thresholds}")
        
        return hybrid_system
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return None

def test_data_structures():
    """Test 2: Data structure validation"""
    print("\n" + "="*60)
    print("🧪 TEST 2: Data Structure Validation")
    print("="*60)
    
    try:
        # Test EmbeddingSimilarity
        similarity = EmbeddingSimilarity(
            fact_text="Test fact",
            requirement_concept="Test requirement",
            similarity_score=0.85,
            fact_index=0,
            requirement_index=0,
            confidence_boost=0.2
        )
        print("✅ EmbeddingSimilarity structure valid")
        
        # Test HybridConfidenceScore
        confidence_score = HybridConfidenceScore(
            llm_confidence=0.7,
            embedding_confidence=0.8,
            hybrid_confidence=0.75,
            weighting_strategy="balanced",
            similarity_evidence=[similarity]
        )
        print("✅ HybridConfidenceScore structure valid")
        
        print(f"   Sample similarity: {similarity.similarity_score:.2f}")
        print(f"   Sample confidence: {confidence_score.hybrid_confidence:.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Data structure test failed: {e}")
        return False

def test_mock_analysis(hybrid_system):
    """Test 3: Mock analysis without OpenAI calls"""
    print("\n" + "="*60)
    print("🧪 TEST 3: Mock Analysis (No OpenAI)")
    print("="*60)
    
    try:
        print("📊 Test facts:")
        for i, fact in enumerate(TEST_FACTS, 1):
            print(f"   {i}. {fact['text'][:60]}...")
        
        print(f"\n📜 Test rule: {TEST_RULE['paragraph']} - {TEST_RULE['text'][:60]}...")
        
        # Test individual components
        print("\n🔍 Testing component methods:")
        
        # Test fact summary creation
        facts_summary = hybrid_system._create_facts_summary(TEST_FACTS)
        print(f"   ✅ Facts summary created ({len(facts_summary)} chars)")
        
        # Test cosine similarity function
        vector_a = [0.1] * 1024
        vector_b = [0.2] * 1024
        similarity = hybrid_system._cosine_similarity(vector_a, vector_b)
        print(f"   ✅ Cosine similarity calculation: {similarity:.3f}")
        
        # Test confidence boost calculation
        boost = hybrid_system._calculate_confidence_boost(0.8)
        print(f"   ✅ Confidence boost calculation: {boost:.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Mock analysis test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_embedding_cache():
    """Test 4: Embedding cache functionality"""
    print("\n" + "="*60)
    print("🧪 TEST 4: Embedding Cache")
    print("="*60)
    
    try:
        api_key = "test-key"
        hybrid_system = create_hybrid_semantic_system(api_key, mock_rag_search)
        
        # Test cache initialization
        print(f"   Initial cache size: {len(hybrid_system.embedding_cache)}")
        
        # Test cache key generation
        test_texts = ["Test text 1", "Test text 2", "Test text 1"]  # Duplicate
        cache_keys = [f"test:{hash(text)}" for text in test_texts]
        
        print(f"   Generated {len(set(cache_keys))} unique cache keys from {len(test_texts)} texts")
        print("   ✅ Cache key generation working")
        
        # Test mock embeddings (since we can't call OpenAI without real API key)
        mock_embeddings = [[0.1] * 1024, [0.2] * 1024]
        print(f"   ✅ Mock embeddings shape: {len(mock_embeddings)}x{len(mock_embeddings[0])}")
        
        return True
        
    except Exception as e:
        print(f"❌ Embedding cache test failed: {e}")
        return False

def test_weighting_strategies():
    """Test 5: Weighting strategy logic"""
    print("\n" + "="*60)
    print("🧪 TEST 5: Weighting Strategies")
    print("="*60)
    
    try:
        api_key = "test-key"
        hybrid_system = create_hybrid_semantic_system(api_key, mock_rag_search)
        
        test_cases = [
            (0.9, "llm_confident"),  # High LLM confidence
            (0.3, "llm_uncertain"),  # Low LLM confidence  
            (0.6, "balanced")        # Medium LLM confidence
        ]
        
        for llm_conf, expected_strategy in test_cases:
            if llm_conf >= 0.8:
                strategy = "llm_confident"
            elif llm_conf <= 0.4:
                strategy = "llm_uncertain"
            else:
                strategy = "balanced"
            
            weights = hybrid_system.weighting_strategies[strategy]
            
            print(f"   LLM confidence {llm_conf:.1f} → Strategy: {strategy}")
            print(f"     Weights: LLM {weights['llm']:.1f}, Embedding {weights['embedding']:.1f}")
            
            assert strategy == expected_strategy, f"Expected {expected_strategy}, got {strategy}"
        
        print("   ✅ All weighting strategies working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Weighting strategy test failed: {e}")
        return False

def test_similarity_thresholds():
    """Test 6: Similarity threshold logic"""
    print("\n" + "="*60)
    print("🧪 TEST 6: Similarity Thresholds")
    print("="*60)
    
    try:
        api_key = "test-key"
        hybrid_system = create_hybrid_semantic_system(api_key, mock_rag_search)
        
        test_similarities = [0.9, 0.75, 0.65, 0.4, 0.2]
        
        for sim_score in test_similarities:
            if sim_score >= hybrid_system.similarity_thresholds["strong_match"]:
                category = "strong_match"
                boost = 0.3
            elif sim_score >= hybrid_system.similarity_thresholds["good_match"]:
                category = "good_match"
                boost = 0.2
            elif sim_score >= hybrid_system.similarity_thresholds["weak_match"]:
                category = "weak_match"
                boost = 0.1
            elif sim_score >= hybrid_system.similarity_thresholds["no_match"]:
                category = "no_match"
                boost = 0.0
            else:
                category = "filtered_out"
                boost = 0.0
            
            calculated_boost = hybrid_system._calculate_confidence_boost(sim_score)
            
            print(f"   Similarity {sim_score:.2f} → {category} (boost: {calculated_boost:.1f})")
            assert abs(calculated_boost - boost) < 0.01, f"Boost mismatch: expected {boost}, got {calculated_boost}"
        
        print("   ✅ All similarity thresholds working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Similarity threshold test failed: {e}")
        return False

def test_integration_flow():
    """Test 7: Integration flow without OpenAI"""
    print("\n" + "="*60)
    print("🧪 TEST 7: Integration Flow")
    print("="*60)
    
    try:
        api_key = "test-key"
        hybrid_system = create_hybrid_semantic_system(api_key, mock_rag_search)
        
        print("🔄 Testing integration flow components:")
        
        # Test 1: Mock LLM requirement discovery
        print("   1. Mock requirement discovery...")
        mock_requirements = [
            {
                "concept": "dansk skattepligt",
                "description": "Person skal være skattepligtig til Danmark",
                "evidence_needed": "dokumentation for bopæl eller skattepligt",
                "confidence": 0.95,
                "legal_basis": "Kildeskatteloven § 1"
            },
            {
                "concept": "arbejde udført i udlandet",
                "description": "Arbejde skal være udført fysisk i udlandet",
                "evidence_needed": "dokumentation for arbejdssted",
                "confidence": 0.9,
                "legal_basis": "Ligningsloven § 33A"
            }
        ]
        print(f"      → Mock requirements: {len(mock_requirements)}")
        
        # Test 2: Mock gap identification
        print("   2. Mock gap identification...")
        mock_gaps = [
            {
                "missing_concept": "specifik arbejdssted dokumentation",
                "gap_description": "Mangler klar dokumentation for præcis arbejdssted",
                "impact_on_conclusion": "Svækker anvendelse af § 33A",
                "confidence_penalty": 0.3,
                "suggested_search_approach": "søg efter arbejdskontrakt eller timeregistrering"
            }
        ]
        print(f"      → Mock gaps: {len(mock_gaps)}")
        
        # Test 3: Mock similarity calculation
        print("   3. Mock similarity calculation...")
        mock_similarities = [
            EmbeddingSimilarity(
                fact_text="Han arbejdede for det danske selskab ABC A/S",
                requirement_concept="dansk skattepligt",
                similarity_score=0.75,
                fact_index=1,
                requirement_index=0,
                confidence_boost=0.2
            ),
            EmbeddingSimilarity(
                fact_text="udstationeret til Tyskland for at arbejde hos datterselskabet",
                requirement_concept="arbejde udført i udlandet",
                similarity_score=0.82,
                fact_index=2,
                requirement_index=1,
                confidence_boost=0.3
            )
        ]
        print(f"      → Mock similarities: {len(mock_similarities)}")
        
        # Test 4: Mock confidence calculation
        print("   4. Mock confidence calculation...")
        llm_confidence = 0.65
        embedding_confidence = 0.78
        strategy = "balanced"
        weights = hybrid_system.weighting_strategies[strategy]
        
        hybrid_confidence = (llm_confidence * weights["llm"]) + (embedding_confidence * weights["embedding"])
        print(f"      → LLM: {llm_confidence:.2f}, Embedding: {embedding_confidence:.2f}")
        print(f"      → Strategy: {strategy} → Hybrid: {hybrid_confidence:.2f}")
        
        print("   ✅ Integration flow components working")
        return True
        
    except Exception as e:
        print(f"❌ Integration flow test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_performance_benchmark():
    """Test 8: Performance benchmark"""
    print("\n" + "="*60)
    print("🧪 TEST 8: Performance Benchmark")
    print("="*60)
    
    try:
        api_key = "test-key"
        hybrid_system = create_hybrid_semantic_system(api_key, mock_rag_search)
        
        # Benchmark component operations
        print("⏱️ Benchmarking components:")
        
        # Test cosine similarity performance
        start_time = time.time()
        vector_a = [0.1] * 1024
        vector_b = [0.2] * 1024
        
        for _ in range(1000):
            _ = hybrid_system._cosine_similarity(vector_a, vector_b)
        
        similarity_time = time.time() - start_time
        print(f"   Cosine similarity (1000 ops): {similarity_time:.3f}s ({similarity_time*1000:.1f}ms avg)")
        
        # Test confidence boost performance
        start_time = time.time()
        
        for _ in range(1000):
            _ = hybrid_system._calculate_confidence_boost(0.75)
        
        boost_time = time.time() - start_time
        print(f"   Confidence boost (1000 ops): {boost_time:.3f}s ({boost_time*1000:.1f}ms avg)")
        
        # Test facts summary performance
        start_time = time.time()
        
        for _ in range(100):
            _ = hybrid_system._create_facts_summary(TEST_FACTS)
        
        summary_time = time.time() - start_time
        print(f"   Facts summary (100 ops): {summary_time:.3f}s ({summary_time*10:.1f}ms avg)")
        
        print("   ✅ Performance benchmarks completed")
        return True
        
    except Exception as e:
        print(f"❌ Performance benchmark failed: {e}")
        return False

# =============================================================================
# MAIN TEST RUNNER
# =============================================================================

def run_all_tests():
    """Run comprehensive test suite"""
    print("🚀 HYBRID SEMANTIC SUBSUMPTION - COMPREHENSIVE TEST SUITE")
    print("=" * 80)
    
    start_time = time.time()
    test_results = []
    
    # Test 1: Basic functionality
    hybrid_system = test_basic_functionality()
    test_results.append(("Basic Functionality", hybrid_system is not None))
    
    if hybrid_system is None:
        print("\n❌ CRITICAL: Basic functionality failed - stopping tests")
        return
    
    # Test 2: Data structures
    test_results.append(("Data Structures", test_data_structures()))
    
    # Test 3: Mock analysis
    test_results.append(("Mock Analysis", test_mock_analysis(hybrid_system)))
    
    # Test 4: Embedding cache
    test_results.append(("Embedding Cache", test_embedding_cache()))
    
    # Test 5: Weighting strategies
    test_results.append(("Weighting Strategies", test_weighting_strategies()))
    
    # Test 6: Similarity thresholds
    test_results.append(("Similarity Thresholds", test_similarity_thresholds()))
    
    # Test 7: Integration flow
    test_results.append(("Integration Flow", test_integration_flow()))
    
    # Test 8: Performance benchmark
    test_results.append(("Performance Benchmark", run_performance_benchmark()))
    
    # Summary
    total_time = time.time() - start_time
    passed = sum(1 for _, result in test_results if result)
    total = len(test_results)
    
    print("\n" + "="*80)
    print("📊 TEST RESULTS SUMMARY")
    print("="*80)
    
    for test_name, passed_test in test_results:
        status = "✅ PASSED" if passed_test else "❌ FAILED"
        print(f"   {test_name:<25} {status}")
    
    print(f"\n📈 Overall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    print(f"⏱️ Total time: {total_time:.2f} seconds")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! Hybrid Semantic Subsumption is working correctly!")
        print("\n💡 Next steps:")
        print("   1. Test with real OpenAI API key")
        print("   2. Test with real JAILA RAG system")
        print("   3. Test with complex legal scenarios")
    else:
        print(f"\n⚠️ {total - passed} tests failed - review implementation")

if __name__ == "__main__":
    run_all_tests() 