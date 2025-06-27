#!/usr/bin/env python3
"""
Test Query Decomposition Strategy
Demonstrerer forskellige typer af query decomposition for juridiske spørgsmål
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.analysis.query_decomposition import (
    QueryDecompositionStrategy, 
    DecompositionConfig, 
    DecompositionStrategy
)

def test_query_decomposition():
    """
    Test forskellige query decomposition scenarios
    """
    print("🚀 TESTING QUERY DECOMPOSITION STRATEGY")
    print("=" * 60)
    
    # Initialize strategy
    config = DecompositionConfig(
        enable_llm_decomposition=False,  # Test without LLM first
        verbose=True
    )
    
    strategy = QueryDecompositionStrategy(config=config, verbose=True)
    
    # Test queries representing different types
    test_queries = [
        # Simple query (should be direct)
        {
            "query": "Hvad er skattepligt?",
            "expected_strategy": DecompositionStrategy.DIRECT,
            "description": "Simple definition query"
        },
        
        # Comparison query
        {
            "query": "Hvad er forskellen mellem løn og honorar skattemæssigt?",
            "expected_strategy": DecompositionStrategy.COMPARISON,
            "description": "Comparison query"
        },
        
        # Multi-concept query
        {
            "query": "Fradrag for hjemmekontor og transport og måltider",
            "expected_strategy": DecompositionStrategy.MULTI_CONCEPT,
            "description": "Multi-concept query"
        },
        
        # Conditional query
        {
            "query": "Hvornår kan man fratrække hjemmekontor?",
            "expected_strategy": DecompositionStrategy.CONDITIONAL,
            "description": "Conditional query"
        },
        
        # Procedural query
        {
            "query": "Hvordan anmeldes maskeret udbytte?",
            "expected_strategy": DecompositionStrategy.PROCEDURAL,
            "description": "Procedural query"
        },
        
        # Complex query
        {
            "query": "Hvordan beskattes maskeret udbytte vs løn for direktører i datterselskaber?",
            "expected_strategy": DecompositionStrategy.COMPARISON,  # Or GENERAL
            "description": "Complex multi-faceted query"
        }
    ]
    
    results = []
    
    for i, test_case in enumerate(test_queries, 1):
        print(f"\n📝 TEST {i}: {test_case['description']}")
        print(f"Query: '{test_case['query']}'")
        print("-" * 50)
        
        try:
            # Process query
            plan = strategy.process_query(test_case['query'])
            
            # Analyze results
            result = {
                "query": test_case['query'],
                "description": test_case['description'],
                "detected_strategy": plan.strategy,
                "expected_strategy": test_case['expected_strategy'],
                "needs_decomposition": plan.needs_decomposition(),
                "subquery_count": len(plan.get_subqueries()),
                "execution_layers": len(plan.get_execution_layers()),
                "estimated_time": plan.estimated_execution_time(),
                "processing_time": plan.processing_time,
                "success": True
            }
            
            # Print results
            print(f"✅ Strategy: {plan.strategy.value}")
            print(f"   Expected: {test_case['expected_strategy'].value}")
            print(f"   Match: {'✅' if plan.strategy == test_case['expected_strategy'] else '❌'}")
            print(f"   Decomposition needed: {plan.needs_decomposition()}")
            print(f"   Subqueries: {len(plan.get_subqueries())}")
            print(f"   Execution layers: {len(plan.get_execution_layers())}")
            print(f"   Processing time: {plan.processing_time:.3f}s")
            
            # Show subqueries if any
            if plan.get_subqueries():
                print("\n   📋 Generated Subqueries:")
                for sq in plan.get_subqueries():
                    print(f"      {sq.id}. [{sq.priority.upper()}] {sq.query}")
                    print(f"         Type: {sq.type.value}, Dependencies: {sq.dependencies}")
            
            # Show execution plan
            if plan.get_execution_layers():
                print("\n   🔄 Execution Plan:")
                for layer in plan.get_execution_layers():
                    print(f"      Layer {layer.layer_number}: {len(layer.subqueries)} queries")
                    for sq in layer.subqueries:
                        print(f"         - {sq.query}")
            
            results.append(result)
            
        except Exception as e:
            print(f"❌ Error processing query: {e}")
            result = {
                "query": test_case['query'],
                "description": test_case['description'],
                "error": str(e),
                "success": False
            }
            results.append(result)
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 SUMMARY")
    print("=" * 60)
    
    successful_tests = [r for r in results if r.get('success', False)]
    failed_tests = [r for r in results if not r.get('success', False)]
    
    print(f"Total tests: {len(results)}")
    print(f"Successful: {len(successful_tests)}")
    print(f"Failed: {len(failed_tests)}")
    
    if successful_tests:
        print(f"\n✅ Strategy Detection Accuracy:")
        correct_strategies = [
            r for r in successful_tests 
            if r['detected_strategy'] == r['expected_strategy']
        ]
        accuracy = len(correct_strategies) / len(successful_tests) * 100
        print(f"   {accuracy:.1f}% ({len(correct_strategies)}/{len(successful_tests)})")
        
        print(f"\n📈 Decomposition Statistics:")
        decomposed_queries = [r for r in successful_tests if r['needs_decomposition']]
        print(f"   Queries decomposed: {len(decomposed_queries)}/{len(successful_tests)}")
        
        if decomposed_queries:
            avg_subqueries = sum(r['subquery_count'] for r in decomposed_queries) / len(decomposed_queries)
            avg_layers = sum(r['execution_layers'] for r in decomposed_queries) / len(decomposed_queries)
            avg_time = sum(r['processing_time'] for r in successful_tests) / len(successful_tests)
            
            print(f"   Average subqueries: {avg_subqueries:.1f}")
            print(f"   Average execution layers: {avg_layers:.1f}")
            print(f"   Average processing time: {avg_time:.3f}s")
    
    if failed_tests:
        print(f"\n❌ Failed Tests:")
        for test in failed_tests:
            print(f"   - {test['description']}: {test.get('error', 'Unknown error')}")
    
    print("\n🎯 Next Steps:")
    print("   1. Integrate with LLM for advanced decomposition")
    print("   2. Implement parallel execution")
    print("   3. Add result synthesis")
    print("   4. Test with real search integration")

def test_specific_scenarios():
    """
    Test specific Danish legal scenarios
    """
    print("\n🇩🇰 TESTING DANISH LEGAL SCENARIOS")
    print("=" * 60)
    
    config = DecompositionConfig(verbose=True)
    strategy = QueryDecompositionStrategy(config=config)
    
    danish_queries = [
        "Kan jeg fratrække hjemmekontor når jeg arbejder hybrid?",
        "Hvad sker hvis jeg glemmer at anmelde maskeret udbytte?",
        "Forskellen på A-skat og B-skat for freelancere",
        "Hvordan opgøres goodwill ved salg af virksomhed?",
        "§ 16A stk. 5 om renter og udbytte",
    ]
    
    for query in danish_queries:
        print(f"\n📝 Query: '{query}'")
        print("-" * 40)
        
        try:
            plan = strategy.process_query(query)
            print(f"Strategy: {plan.strategy.value}")
            print(f"Subqueries: {len(plan.get_subqueries())}")
            
            for sq in plan.get_subqueries():
                print(f"  - {sq.query}")
                
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    test_query_decomposition()
    test_specific_scenarios() 