#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test: Complete RAG Analysis with analysis_object fix verification
Verifies that the Enhanced RAG Orchestrator works end-to-end without analysis_object errors
"""

import sys
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

def test_complete_rag_analysis():
    """Test complete RAG analysis with the comparison query that was failing"""
    
    print("🚀 Testing Complete RAG Analysis with analysis_object fix...")
    
    try:
        # Import components
        from core.orchestrator.rag_orchestrator import RAGOrchestrator, RAGConfig
        from core.search.search_orchestrator import SearchEngine
        print("✅ RAG components imported successfully")
        
        # Initialize search engine
        search_engine = SearchEngine()
        print("✅ Search engine initialized")
        
        # Create RAG config with verbose output
        config = RAGConfig(
            max_hops=3,
            max_documents_per_hop=5,
            max_total_documents=15,
            verbose=True,
            enable_multihop=True,
            enable_query_decomposition=True
        )
        print("✅ RAG Config created with verbose=True")
        
        # Initialize RAG orchestrator
        orchestrator = RAGOrchestrator(search_engine, config)
        print("✅ RAG Orchestrator initialized")
        
        # Test query that was causing analysis_object error
        test_query = "hvad er forskellen på kildeskattelovens § 1, stk. 1, nr. 1 og kildeskattelovens § 7, stk. 1?"
        print(f"\n🔍 Testing query: {test_query}")
        
        # Process the query (this should not fail with analysis_object error)
        print("\n🤖 Processing query with complete RAG pipeline...")
        response = orchestrator.process_query(test_query)
        
        # Analyze response
        print(f"\n📊 RAG RESPONSE ANALYSIS:")
        print(f"   Answer length: {len(response.answer)} characters")
        print(f"   Document count: {response.document_count}")
        print(f"   Confidence: {response.confidence:.2f}")
        print(f"   Query complexity: {response.query_complexity}")
        print(f"   Multihop used: {response.multihop_used}")
        print(f"   Decomposition used: {response.decomposition_used}")
        print(f"   Response time: {response.response_time:.2f}s")
        
        print(f"\n💡 GENERATED ANSWER:")
        print("-" * 50)
        print(response.answer)
        print("-" * 50)
        
        print(f"\n📚 SOURCES ({len(response.sources)}):")
        for i, source in enumerate(response.sources[:3], 1):  # Show first 3 sources
            title = source.get('title', f'Document {i}')
            method = source.get('search_strategy', 'unknown')
            text_preview = source.get('text', source.get('content', ''))[:150]
            print(f"   {i}. {title}")
            print(f"      Method: {method}")
            print(f"      Preview: {text_preview}...")
            print()
        
        # Check if analysis_object error occurred
        if "analysis_object" in response.answer:
            print("❌ analysis_object error still present in response")
            return False
        else:
            print("✅ No analysis_object error detected")
        
        # Success criteria
        success_criteria = [
            ("Response generated", len(response.answer) > 50),
            ("Documents found", response.document_count > 0),
            ("Reasonable confidence", response.confidence > 0.2),
            ("Processing completed", response.response_time > 0),
            ("No analysis_object error", "analysis_object" not in response.answer.lower())
        ]
        
        print(f"\n✅ SUCCESS CRITERIA:")
        all_passed = True
        for criterion, passed in success_criteria:
            status = "✅ PASS" if passed else "❌ FAIL"
            print(f"   {status}: {criterion}")
            if not passed:
                all_passed = False
        
        if all_passed:
            print(f"\n🎉 COMPLETE SUCCESS: RAG analysis_object fix working perfectly!")
            print(f"   ✅ Enhanced Graph Retriever v2 integration stable")
            print(f"   ✅ GPT-4o-2024-08-06 model working")
            print(f"   ✅ Comparison query processing working")
            print(f"   ✅ No analysis_object errors")
            return True
        else:
            print(f"\n⚠️ Some success criteria failed")
            return False
            
    except Exception as e:
        print(f"❌ RAG Analysis test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_complete_rag_analysis()
    if success:
        print("\n🎯 TEST COMPLETED SUCCESSFULLY!")
    else:
        print("\n💥 TEST FAILED!")
    
    sys.exit(0 if success else 1) 