#!/usr/bin/env python3
"""
Test Enhanced RAG Orchestrator with juridisk_rag_langchain.py logic
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "- gamle filer"))

from core.orchestrator.rag_orchestrator import RAGOrchestrator, RAGConfig
from search_engine import SearchEngine

def test_enhanced_rag_orchestrator():
    """Test the enhanced RAG Orchestrator"""
    print('🚀 Testing Enhanced RAG Orchestrator with juridisk_rag_langchain.py logic...')

    try:
        # Initialize search engine
        search_engine = SearchEngine()
        
        # Create enhanced config
        config = RAGConfig(
            max_hops=3,
            max_documents_per_hop=5,
            enable_multihop=True,
            enable_query_decomposition=True,
            verbose=True
        )
        
        # Initialize RAG Orchestrator
        rag = RAGOrchestrator(search_engine, config)
        
        # Test comparison query (should trigger Enhanced Graph Retriever)
        test_query = 'hvad er forskellen på kildeskattelovens § 1, stk. 1, nr. 1 og kildeskattelovens § 7, stk. 1?'
        
        print(f'\n❓ Testing query: {test_query}')
        print('=' * 80)
        
        # Process query
        result = rag.process_query(test_query)
        
        print(f'\n✅ RAG ORCHESTRATOR RESULTS:')
        print(f'   Answer length: {len(result.answer)} characters')
        print(f'   Document count: {result.document_count}')
        print(f'   Confidence: {result.confidence:.2%}')
        print(f'   Query complexity: {result.query_complexity}')
        print(f'   Multihop used: {result.multihop_used}')
        print(f'   Decomposition used: {result.decomposition_used}')
        print(f'   Response time: {result.response_time:.2f}s')
        
        print(f'\n📋 Reasoning path:')
        for i, step in enumerate(result.reasoning_path, 1):
            print(f'   {i}. {step}')
        
        print(f'\n📚 Sources found:')
        for i, source in enumerate(result.sources[:5], 1):
            strategy = source.get('search_strategy', 'unknown')
            hop = source.get('hop_number', 1)
            title = source.get('title', 'N/A')[:50]
            print(f'   {i}. {strategy} (hop {hop}): {title}...')
        
        print(f'\n💬 Answer preview:')
        print(f'   {result.answer[:200]}...')
        
        print(f'\n🎯 SUCCESS: Enhanced RAG Orchestrator working with juridisk_rag_langchain.py logic!')
        
        return True
        
    except Exception as e:
        print(f'❌ ERROR: {e}')
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_enhanced_rag_orchestrator() 