#!/usr/bin/env python3
"""
Debug test for graph retriever integration in RAG system
"""

import logging
logging.basicConfig(level=logging.DEBUG)

from core.simple_rag import SimpleRAG

def test_rag_graph_debug():
    print("="*60)
    print("DEBUG: RAG GRAPH INTEGRATION")
    print("="*60)
    
    # Test 1: Opret SimpleRAG med graph enabled
    print("\n1. OPRETTER SIMPLE RAG MED GRAPH...")
    rag = SimpleRAG(enable_graph=True)
    
    print(f"   Graph enabled: {rag.graph_enabled}")
    print(f"   Graph integration: {rag.graph_integration is not None}")
    
    # Test 2: Få system status
    print("\n2. SYSTEM STATUS...")
    status = rag.get_system_status()
    print(f"   Graph available: {status['graph_system']['available']}")
    print(f"   Graph enabled: {status['graph_system']['enabled']}")
    print(f"   Integration active: {status['graph_system']['integration_active']}")
    
    if 'details' in status['graph_system']:
        print(f"   Graph details: {status['graph_system']['details']}")
    if 'error' in status['graph_system']:
        print(f"   Graph error: {status['graph_system']['error']}")
    
    # Test 3: Health check
    print("\n3. HEALTH CHECK...")
    health = rag.health_check()
    print(f"   Overall healthy: {health['overall_healthy']}")
    if health['issues']:
        print(f"   Issues: {health['issues']}")
    
    # Test 4: Test simple query
    print("\n4. TEST QUERY...")
    test_query = "Ligningslovens § 15P udlejning"
    print(f"   Query: {test_query}")
    
    try:
        result = rag.ask(test_query)
        print(f"   Chunks found: {len(result.chunks)}")
        print(f"   Confidence: {result.confidence}")
        print(f"   Metadata: {result.metadata}")
        print(f"   Answer length: {len(result.answer)}")
        print(f"   Answer preview: {result.answer[:100]}...")
    except Exception as e:
        print(f"   Error: {e}")
        import traceback
        traceback.print_exc()
    
    # Test 5: Force graph usage
    print("\n5. FORCE GRAPH USAGE...")
    try:
        result = rag.ask(test_query, enable_graph_for_query=True)
        print(f"   Chunks found: {len(result.chunks)}")
        print(f"   Confidence: {result.confidence}")
        print(f"   Graph used: {result.metadata.get('graph_enabled', False)}")
        print(f"   Retrieval method: {result.metadata.get('retrieval_method', 'unknown')}")
    except Exception as e:
        print(f"   Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("DEBUG COMPLETE")
    print("="*60)

if __name__ == "__main__":
    test_rag_graph_debug()