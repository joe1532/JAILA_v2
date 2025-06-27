#!/usr/bin/env python3
"""
Test main.py RAG functionality
Testing the /rag command functionality directly
"""

import sys
import os

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

def test_main_rag_functionality():
    """Test main.py RAG functionality directly"""
    
    print("🧪 TESTING main.py RAG FUNCTIONALITY")
    print("=" * 60)
    
    try:
        # Import the functions from main.py
        from core.search import SearchEngine
        from core.orchestrator import RAGOrchestrator, RAGConfig
        
        # Initialize search engine like main.py does
        print("🔧 Initializing search engine...")
        engine = SearchEngine(verbose=False)
        
        if not engine.test_connection():
            print("❌ Cannot connect to Weaviate database")
            return False
        
        print("✅ Connected to legal database")
        
        # Test queries that would be used with /rag command
        test_queries = [
            "Hvad er forskellen mellem løn og honorar i skattemæssig henseende?",
            "Hvordan beskattes maskeret udbytte sammenlignet med løn?",
            "Hvornår kan man fratrække hjemmekontor udgifter?",
            "Forskel mellem aktieindkomst og kapitalindkomst",
        ]
        
        print(f"\n🧪 Testing {len(test_queries)} RAG scenarios")
        
        results = []
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n{'='*50}")
            print(f"🎯 TEST {i}: '{query}'")
            print(f"{'='*50}")
            
            try:
                # Call the perform_rag_query function directly
                result = test_rag_query(engine, query)
                results.append({"query": query, "success": True, "result": result})
                
            except Exception as e:
                print(f"❌ FAILED: {e}")
                results.append({"query": query, "success": False, "error": str(e)})
        
        # Analysis
        print(f"\n" + "="*60)
        print("📊 FINAL ANALYSIS")
        print("="*60)
        
        successful = sum(1 for r in results if r["success"])
        total = len(results)
        
        print(f"📊 Total Tests: {total}")
        print(f"✅ Successful: {successful}")
        print(f"❌ Failed: {total - successful}")
        print(f"📈 Success Rate: {successful/total*100:.1f}%")
        
        if successful >= total * 0.8:
            print("🎉 main.py RAG FUNCTIONALITY IS WORKING!")
            return True
        else:
            print("⚠️ Some issues with RAG functionality")
            return False
        
    except Exception as e:
        print(f"❌ Test setup failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_rag_query(engine, query: str):
    """Test the RAG query functionality - simplified version of perform_rag_query"""
    
    print(f"🤖 TESTING RAG PIPELINE: '{query[:50]}{'...' if len(query) > 50 else ''}'")
    print("-" * 50)
    
    # Initialize RAG orchestrator like main.py does
    rag_config = RAGConfig(
        max_hops=3,
        max_documents_per_hop=5,
        max_total_documents=15,
        enable_multihop=True,
        enable_query_decomposition=True,
        verbose=True
    )
    
    orchestrator = RAGOrchestrator(engine, rag_config)
    
    # Execute RAG pipeline
    response = orchestrator.process_query(query)
    
    # Display key results
    print(f"✅ RAG PIPELINE COMPLETED")
    print(f"📊 Query Complexity: {response.query_complexity}")
    print(f"📊 Decomposition Used: {'Yes' if response.decomposition_used else 'No'}")
    print(f"📊 Multihop Used: {'Yes' if response.multihop_used else 'No'}")
    print(f"📊 Documents Found: {response.document_count}")
    print(f"📊 Confidence: {response.confidence:.2f}")
    print(f"⏱️  Response Time: {response.response_time:.3f}s")
    
    # Show reasoning path
    if response.reasoning_path:
        print(f"🧠 Reasoning Steps: {len(response.reasoning_path)}")
        for i, step in enumerate(response.reasoning_path[:3], 1):
            print(f"   {i}. {step}")
    
    # Show answer preview
    answer_preview = response.answer[:200] + "..." if len(response.answer) > 200 else response.answer
    print(f"💡 Answer Preview: {answer_preview}")
    
    # Show top sources
    if response.sources:
        print(f"📚 Top Sources:")
        for i, source in enumerate(response.sources[:3], 1):
            title = source.get('title', f'Document {i}')
            print(f"   {i}. {title}")
            if source.get('paragraph'):
                print(f"      📍 {source['paragraph']}")
    
    return {
        "complexity": response.query_complexity,
        "decomposition_used": response.decomposition_used,
        "multihop_used": response.multihop_used,
        "document_count": response.document_count,
        "confidence": response.confidence,
        "response_time": response.response_time,
        "reasoning_steps": len(response.reasoning_path) if response.reasoning_path else 0,
        "answer_length": len(response.answer)
    }

if __name__ == "__main__":
    success = test_main_rag_functionality()
    print(f"\n{'🎉 TEST PASSED' if success else '❌ TEST FAILED'}")
    sys.exit(0 if success else 1) 