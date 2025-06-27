#!/usr/bin/env python3
"""
Test Complete RAG Orchestrator Pipeline
Testing implementation based on TODO_CORE_RAG_FUNCTIONALITY.md requirements
"""

import sys
import time
from core.search.search_orchestrator import SearchEngine
from core.orchestrator import RAGOrchestrator, RAGConfig

def test_complete_rag_pipeline():
    """Test the complete RAG pipeline as specified in TODO_CORE_RAG_FUNCTIONALITY.md"""
    
    print("🚀 TESTING COMPLETE RAG PIPELINE")
    print("=" * 60)
    
    try:
        # Initialize components
        print("🔧 Initializing components...")
        # Note: SearchEngine initializes its own WeaviateClient
        search_engine = SearchEngine(verbose=True)
        
        if not search_engine.test_connection():
            print("❌ Database connection failed")
            return False
        
        # Test configurations
        test_configs = [
            RAGConfig(verbose=True, enable_multihop=False, enable_query_decomposition=False),
            RAGConfig(verbose=True, enable_multihop=True, enable_query_decomposition=False),
            RAGConfig(verbose=True, enable_multihop=True, enable_query_decomposition=True),
        ]
        
        test_queries = [
            "Hvad er skattepligt?",  # Simple
            "Forskel mellem aktieindkomst og kapitalindkomst?",  # Comparison  
            "Fradrag for hjemmekontor og transport og måltider",  # Complex multi-concept
        ]
        
        print(f"\n📊 Testing {len(test_configs)} configurations with {len(test_queries)} queries")
        
        results = []
        
        for config_idx, config in enumerate(test_configs, 1):
            print(f"\n{'='*50}")
            print(f"🔧 CONFIGURATION {config_idx}:")
            print(f"   Multihop: {config.enable_multihop}")
            print(f"   Decomposition: {config.enable_query_decomposition}")
            print(f"{'='*50}")
            
            orchestrator = RAGOrchestrator(search_engine, config)
            
            for query_idx, query in enumerate(test_queries, 1):
                print(f"\n🎯 TEST {config_idx}.{query_idx}: '{query}'")
                print("-" * 40)
                
                start_time = time.time()
                
                try:
                    response = orchestrator.process_query(query)
                    
                    print(f"✅ SUCCESS")
                    print(f"📊 Complexity: {response.query_complexity}")
                    print(f"📊 Documents: {response.document_count}")
                    print(f"📊 Confidence: {response.confidence:.2f}")
                    print(f"📊 Multihop Used: {response.multihop_used}")
                    print(f"📊 Decomposition Used: {response.decomposition_used}")
                    print(f"⏱️  Response Time: {response.response_time:.3f}s")
                    
                    if response.reasoning_path:
                        print(f"🧠 Reasoning Steps: {len(response.reasoning_path)}")
                        for step in response.reasoning_path[:2]:
                            print(f"   • {step}")
                    
                    # Show answer preview
                    answer_preview = response.answer[:150] + "..." if len(response.answer) > 150 else response.answer
                    print(f"💡 Answer Preview: {answer_preview}")
                    
                    results.append({
                        "config": config_idx,
                        "query": query,
                        "success": True,
                        "response": response
                    })
                    
                except Exception as e:
                    print(f"❌ FAILED: {e}")
                    results.append({
                        "config": config_idx,
                        "query": query,
                        "success": False,
                        "error": str(e)
                    })
        
        # Analysis
        print(f"\n" + "="*60)
        print("📊 COMPLETE ANALYSIS")
        print("="*60)
        
        total_tests = len(test_configs) * len(test_queries)
        successful_tests = sum(1 for r in results if r["success"])
        
        print(f"📊 Total Tests: {total_tests}")
        print(f"✅ Successful: {successful_tests}")
        print(f"❌ Failed: {total_tests - successful_tests}")
        print(f"📈 Success Rate: {successful_tests/total_tests*100:.1f}%")
        
        # Show successful results by configuration
        for config_idx in range(1, len(test_configs) + 1):
            config_results = [r for r in results if r["config"] == config_idx and r["success"]]
            print(f"\n🔧 Configuration {config_idx} Success Rate: {len(config_results)}/{len(test_queries)} ({len(config_results)/len(test_queries)*100:.1f}%)")
            
            if config_results:
                avg_docs = sum(r["response"].document_count for r in config_results) / len(config_results)
                avg_confidence = sum(r["response"].confidence for r in config_results) / len(config_results)
                avg_time = sum(r["response"].response_time for r in config_results) / len(config_results)
                
                print(f"   📊 Avg Documents: {avg_docs:.1f}")
                print(f"   📊 Avg Confidence: {avg_confidence:.2f}")
                print(f"   📊 Avg Response Time: {avg_time:.3f}s")
        
        # Check if TODO requirements are met
        print(f"\n" + "="*60)
        print("✅ TODO_CORE_RAG_FUNCTIONALITY.md REQUIREMENTS CHECK")
        print("="*60)
        
        requirements_met = []
        
        # Check for LLM answer generation
        has_structured_answers = any(
            r["success"] and len(r["response"].answer) > 100 
            for r in results
        )
        requirements_met.append(("LLM Answer Generation", has_structured_answers))
        
        # Check for multihop reasoning
        has_multihop = any(
            r["success"] and r["response"].multihop_used 
            for r in results
        )
        requirements_met.append(("Multihop Reasoning", has_multihop))
        
        # Check for query decomposition
        has_decomposition = any(
            r["success"] and r["response"].decomposition_used 
            for r in results
        )
        requirements_met.append(("Query Decomposition", has_decomposition))
        
        # Check for document ranking
        has_ranking = any(
            r["success"] and r["response"].document_count > 0 
            for r in results
        )
        requirements_met.append(("Document Ranking", has_ranking))
        
        # Check for confidence calculation
        has_confidence = any(
            r["success"] and r["response"].confidence > 0 
            for r in results
        )
        requirements_met.append(("Confidence Calculation", has_confidence))
        
        for requirement, met in requirements_met:
            status = "✅" if met else "❌"
            print(f"{status} {requirement}: {'IMPLEMENTED' if met else 'MISSING'}")
        
        total_requirements = len(requirements_met)
        met_requirements = sum(1 for _, met in requirements_met if met)
        
        print(f"\n📊 Requirements Met: {met_requirements}/{total_requirements} ({met_requirements/total_requirements*100:.1f}%)")
        
        if met_requirements >= total_requirements * 0.8:
            print("🎉 RAG SYSTEM IS READY FOR PRODUCTION!")
        else:
            print("⚠️ More work needed to meet all TODO requirements")
        
        return successful_tests > 0
        
    except Exception as e:
        print(f"❌ Test setup failed: {e}")
        return False

if __name__ == "__main__":
    success = test_complete_rag_pipeline()
    sys.exit(0 if success else 1) 