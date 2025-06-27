#!/usr/bin/env python3
"""Quick RAG Test"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from core.search import SearchEngine
    from core.llm import LLMManager, LLMConfig, LLMModel
    
    print("🔍 Testing search...")
    engine = SearchEngine(verbose=False)
    docs = engine.search('kildeskattelovens § 7, stk. 1', limit=2)
    print(f"   Found: {len(docs)} documents")
    
    print("🤖 Testing LLM...")
    config = LLMConfig(model=LLMModel.GPT4O, max_tokens=200)
    llm = LLMManager(config)
    print("   LLM initialized")
    
    if docs:
        context = docs[0].get('text', '')[:300]
        prompt = f"Spørgsmål: Hvad er kildeskattelovens § 7, stk. 1?\n\nContext: {context}\n\nSvar kort:"
        
        print("   Generating answer...")
        response = llm.generate(prompt)
        print(f"\n💡 SVAR: {response.content}")
        print(f"💰 Cost: ${response.cost:.4f}")
        
    print("\n✅ BASIC RAG WORKS! Ready to build SimpleRAG!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc() 