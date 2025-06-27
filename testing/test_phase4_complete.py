#!/usr/bin/env python3
"""
PHASE 4 COMPLETE INTEGRATION TEST
Test the complete modular JAILA RAG system with main.py API
"""

import time
import sys
import os

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

def test_complete_system():
    """Test complete Phase 4 system"""
    
    print("🧪 PHASE 4 COMPLETE INTEGRATION TEST")
    print("=" * 50)
    
    try:
        # Test 1: Import main.py
        print("1️⃣ Testing main.py import...")
        from main import MultihopJuridiskRAG, create_rag_system, quick_ask
        print("   ✅ Main API imported successfully")
        
        # Test 2: Initialize RAG system
        print("\n2️⃣ Testing RAG system initialization...")
        rag = MultihopJuridiskRAG(verbose=False)
        print("   ✅ RAG system initialized")
        
        # Test 3: Test system health
        print("\n3️⃣ Testing system health...")
        healthy = rag.test_connection()
        print(f"   System healthy: {'✅' if healthy else '❌'}")
        
        # Test 4: Test backwards compatibility API
        print("\n4️⃣ Testing backwards compatibility API...")
        methods_to_test = [
            'ask', 'multihop_reasoning', 'simple_search', 
            'get_chunk_by_id', 'detect_nummer_references', 
            'detect_stykke_references', 'test_connection',
            'get_system_status', 'get_cost_summary'
        ]
        
        for method_name in methods_to_test:
            has_method = hasattr(rag, method_name)
            print(f"   {method_name}: {'✅' if has_method else '❌'}")
        
        # Test 5: Test question answering
        print("\n5️⃣ Testing question answering...")
        test_question = "§ 2"
        result = rag.ask(test_question)
        
        required_fields = ['answer', 'confidence', 'reasoning_type', 'generation_time']
        api_compatible = all(field in result for field in required_fields)
        print(f"   API compatibility: {'✅' if api_compatible else '❌'}")
        print(f"   Answer length: {len(result['answer'])} chars")
        print(f"   Confidence: {result['confidence']:.2f}")
        print(f"   Reasoning type: {result['reasoning_type']}")
        
        # Test 6: Test session management
        print("\n6️⃣ Testing session management...")
        session_id = rag.create_session()
        session_created = session_id is not None
        print(f"   Session created: {'✅' if session_created else '❌'}")
        
        if session_created:
            # Test session-based question
            result2 = rag.ask("Hvad betyder det?", session_id=session_id)
            session_answer = len(result2['answer']) > 0
            print(f"   Session question: {'✅' if session_answer else '❌'}")
            
            # Test session summary
            summary = rag.get_session_summary(session_id)
            has_summary = summary is not None
            print(f"   Session summary: {'✅' if has_summary else '❌'}")
        
        # Test 7: Test multihop reasoning
        print("\n7️⃣ Testing multihop reasoning...")
        complex_question = "Hvordan beregnes maskeret udbytte og hvilke betingelser skal være opfyldt?"
        multihop_result = rag.multihop_reasoning(complex_question)
        multihop_works = multihop_result['reasoning_type'] in ['multihop', 'single_hop']
        print(f"   Multihop reasoning: {'✅' if multihop_works else '❌'}")
        print(f"   Reasoning type: {multihop_result['reasoning_type']}")
        
        # Test 8: Test factory functions
        print("\n8️⃣ Testing factory functions...")
        rag2 = create_rag_system(verbose=False)
        factory_works = rag2 is not None
        print(f"   Factory function: {'✅' if factory_works else '❌'}")
        
        quick_answer = quick_ask("§ 1", "http://localhost:8080")
        quick_works = len(quick_answer) > 0
        print(f"   Quick ask function: {'✅' if quick_works else '❌'}")
        
        # Test 9: Test legacy compatibility
        print("\n9️⃣ Testing legacy compatibility...")
        from main import WeaviateRetriever
        retriever = WeaviateRetriever()
        legacy_works = retriever is not None
        print(f"   Legacy retriever: {'✅' if legacy_works else '❌'}")
        
        # Test 10: Performance benchmark
        print("\n🔟 Performance benchmark...")
        start_time = time.time()
        for i in range(3):
            quick_result = rag.ask("§ 2")
        avg_time = (time.time() - start_time) / 3
        performance_ok = avg_time < 10.0  # Should respond within 10 seconds
        print(f"   Average response time: {avg_time:.3f}s {'✅' if performance_ok else '❌'}")
        
        # Final assessment
        print("\n" + "=" * 50)
        print("📊 PHASE 4 TEST SUMMARY:")
        
        test_results = [
            ("Import", True),
            ("Initialization", True),
            ("System Health", healthy),
            ("API Compatibility", api_compatible),
            ("Question Answering", len(result['answer']) > 0),
            ("Session Management", session_created),
            ("Multihop Reasoning", multihop_works),
            ("Factory Functions", factory_works and quick_works),
            ("Legacy Compatibility", legacy_works),
            ("Performance", performance_ok)
        ]
        
        passed_tests = sum(1 for _, passed in test_results if passed)
        total_tests = len(test_results)
        
        for test_name, passed in test_results:
            print(f"   {test_name}: {'✅ PASS' if passed else '❌ FAIL'}")
        
        print(f"\n🎯 OVERALL RESULT: {passed_tests}/{total_tests} tests passed")
        
        if passed_tests == total_tests:
            print("🎉 ALL TESTS PASSED - PHASE 4 COMPLETE!")
            print("\n✨ MODULAR JAILA RAG SYSTEM IS READY FOR PRODUCTION!")
            
            # Print final statistics
            status = rag.get_system_status()
            print(f"\n📈 SYSTEM STATISTICS:")
            print(f"   Components healthy: {sum(status['components'].values())}/{len(status['components'])}")
            print(f"   Total cost: ${status['statistics']['llm_stats']['total_cost']:.4f}")
            print(f"   Queries processed: {status['statistics']['llm_stats']['query_count']}")
            
            return True
        else:
            print(f"❌ {total_tests - passed_tests} tests failed")
            return False
            
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_complete_system()
    sys.exit(0 if success else 1) 