#!/usr/bin/env python3
"""
Test LLM functionality with user's API key
"""

import os
import sys

def test_llm_config():
    """Test LLM configuration and API key"""
    print("🧪 Testing LLM Configuration...")
    
    try:
        from core.llm import LLMManager, LLMConfig
        
        # Check environment variables
        openai_key = os.getenv("OPENAI_API_KEY")
        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        
        print(f"🔑 OpenAI API Key: {'✅ SET' if openai_key else '❌ NOT SET'}")
        print(f"🔑 Anthropic API Key: {'✅ SET' if anthropic_key else '❌ NOT SET'}")
        
        # Test config validation
        config = LLMConfig()
        is_valid = config.validate()
        
        print(f"⚙️ Config Valid: {'✅ YES' if is_valid else '❌ NO'}")
        print(f"🤖 Primary Model: {config.model.value}")
        print(f"🔄 Fallback Model: {config.fallback_model.value}")
        
        if is_valid:
            # Test LLM Manager
            print("\n🔧 Testing LLM Manager...")
            manager = LLMManager(config, verbose=True)
            print("✅ LLM Manager initialized successfully")
            
            # Test simple query
            print("\n🧠 Testing simple LLM query...")
            response = manager.generate_response(
                "Hvad er ligningslovens § 2?",
                max_tokens=100
            )
            
            if response and response.content:
                print("✅ LLM Response generated successfully")
                print(f"📝 Response preview: {response.content[:200]}...")
                return True
            else:
                print("❌ LLM failed to generate response")
                return False
        else:
            print("❌ Cannot test LLM Manager - config invalid")
            return False
            
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ LLM test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_full_rag_with_llm():
    """Test full RAG pipeline with LLM"""
    print("\n🚀 Testing Full RAG with LLM...")
    
    try:
        from core.search import SearchEngine
        from core.orchestrator import RAGOrchestrator, RAGConfig
        
        # Initialize search engine
        print("🔧 Initializing search engine...")
        search_engine = SearchEngine(verbose=False)
        
        if not search_engine.test_connection():
            print("❌ Cannot connect to Weaviate - skipping RAG test")
            return False
            
        # Initialize RAG orchestrator with LLM enabled
        print("🔧 Initializing RAG orchestrator...")
        rag_config = RAGConfig(
            max_total_documents=5,
            enable_query_decomposition=True,
            enable_multihop=True,
            verbose=True
        )
        
        orchestrator = RAGOrchestrator(search_engine, rag_config)
        
        # Test RAG query
        test_query = "Hvad er ligningslovens § 16 om personalegoder?"
        print(f"\n🧠 Testing RAG query: '{test_query}'")
        
        response = orchestrator.process_query(test_query)
        
        if response and response.answer:
            print("✅ RAG with LLM successful!")
            print(f"📊 Confidence: {response.confidence:.2f}")
            print(f"📊 Documents used: {response.document_count}")
            print(f"⏱️ Response time: {response.response_time:.2f}s")
            print(f"🤖 Answer preview: {response.answer[:300]}...")
            return True
        else:
            print("❌ RAG failed to generate answer")
            return False
            
    except Exception as e:
        print(f"❌ RAG test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test function"""
    print("🎯 TESTING LLM FUNCTIONALITY WITH YOUR API KEY")
    print("=" * 60)
    
    # Test 1: LLM Config and Manager
    llm_ok = test_llm_config()
    
    # Test 2: Full RAG with LLM (only if LLM works)
    if llm_ok:
        rag_ok = test_full_rag_with_llm()
    else:
        rag_ok = False
        print("\n⚠️ Skipping RAG test - LLM not working")
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY:")
    print(f"  - LLM Functionality: {'✅ PASS' if llm_ok else '❌ FAIL'}")
    print(f"  - RAG with LLM: {'✅ PASS' if rag_ok else '❌ FAIL'}")
    
    if llm_ok and rag_ok:
        print("\n🎉 SUCCESS! LLM functionality ready - du kan nu få komplette AI svar!")
        print("\n🚀 Prøv disse kommandoer i JAILA RAG:")
        print("   /rag firmabil beregning")
        print("   /rag hvad er § 16 personalegoder?")
        print("   /rag sammenlign § 15P og § 15Q")
    else:
        print("\n⚠️ LLM functionality ikke klar - check API keys og connectivity")
    
    return 0 if (llm_ok and rag_ok) else 1

if __name__ == "__main__":
    sys.exit(main()) 