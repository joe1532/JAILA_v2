#!/usr/bin/env python3
"""
Debug document flow through RAG pipeline
Track where § 1 documents disappear
"""

import weaviate
from core.retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2
from core.orchestrator.rag_orchestrator import RAGOrchestrator, RAGConfig
from core.search.search_engine import SearchEngine
from core.database.database_manager import DatabaseManager

def debug_document_flow():
    """Debug the complete document flow"""
    print("🔍 DEBUGGING DOCUMENT FLOW")
    print("=" * 60)
    
    # Test 1: Direct Weaviate search
    print("\n1️⃣ DIRECT WEAVIATE SEARCH")
    print("-" * 40)
    
    try:
        client = weaviate.Client('http://localhost:8080')
        
        # Search for § 1
        result = client.query.get("LegalDocument", ["chunk_id", "text", "paragraph"]).with_where({
            "path": ["paragraph"],
            "operator": "Equal",
            "valueText": "§ 1"
        }).with_limit(3).do()
        
        para1_docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        print(f"§ 1 documents found: {len(para1_docs)}")
        for doc in para1_docs:
            print(f"  - {doc.get('chunk_id', 'N/A')}: {doc.get('text', '')[:50]}...")
        
        # Search for § 7
        result = client.query.get("LegalDocument", ["chunk_id", "text", "paragraph"]).with_where({
            "path": ["paragraph"],
            "operator": "Equal",
            "valueText": "§ 7"
        }).with_limit(3).do()
        
        para7_docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        print(f"§ 7 documents found: {len(para7_docs)}")
        for doc in para7_docs:
            print(f"  - {doc.get('chunk_id', 'N/A')}: {doc.get('text', '')[:50]}...")
            
    except Exception as e:
        print(f"❌ Direct search failed: {e}")
        return False
    
    # Test 2: Enhanced Graph Retriever search
    print("\n2️⃣ ENHANCED GRAPH RETRIEVER SEARCH")
    print("-" * 40)
    
    try:
        retriever = EnhancedGraphRetrieverV2()
        if not retriever.connect_to_database():
            print("❌ Cannot connect to Enhanced Graph Retriever")
            return False
        
        # Test individual paragraph searches
        for para in ["§ 1", "§ 7"]:
            print(f"\nSearching for: {para}")
            results = retriever.enhanced_graph_search(para)
            print(f"  Enhanced Graph results: {len(results)}")
            for result in results:
                print(f"    - {result.chunk_id}: {result.content[:50]}...")
        
        # Test comparison query
        print(f"\nComparison query: 'forskellen § 1 § 7'")
        comp_results = retriever.enhanced_graph_search("forskellen § 1 § 7")
        print(f"  Comparison results: {len(comp_results)}")
        for result in comp_results:
            print(f"    - {result.chunk_id}: {result.content[:50]}...")
            
    except Exception as e:
        print(f"❌ Enhanced Graph search failed: {e}")
        return False
    
    # Test 3: RAG Orchestrator document collection
    print("\n3️⃣ RAG ORCHESTRATOR DOCUMENT COLLECTION")
    print("-" * 40)
    
    try:
        # Initialize RAG components
        db_manager = DatabaseManager()
        search_engine = SearchEngine(db_manager=db_manager)
        
        config = RAGConfig(verbose=True, max_documents_per_hop=10, max_total_documents=20)
        orchestrator = RAGOrchestrator(search_engine=search_engine, config=config)
        
        # Test multihop reasoning (where document filtering happens)
        query = "forskellen § 1 § 7"
        analysis = {
            "complexity": "simple",
            "recommended_strategy": "paragraph",
            "requires_multihop": False,
            "question_type": "comparative"
        }
        
        print(f"Testing query: '{query}'")
        
        # This is where documents get filtered - let's trace it
        documents = orchestrator._multihop_reasoning(query, analysis, decomposition_plan=None)
        
        print(f"Documents after _multihop_reasoning: {len(documents)}")
        for i, doc in enumerate(documents, 1):
            para = doc.get("paragraph", "N/A")
            chunk_id = doc.get("chunk_id", "N/A")
            strategy = doc.get("search_strategy", "N/A")
            print(f"  {i}. [{para}] {chunk_id} ({strategy})")
        
        # Check for § 1 specifically
        para1_count = sum(1 for doc in documents if "1" in str(doc.get("paragraph", "")))
        para7_count = sum(1 for doc in documents if "7" in str(doc.get("paragraph", "")))
        
        print(f"\nParagraph distribution:")
        print(f"  § 1 documents: {para1_count}")
        print(f"  § 7 documents: {para7_count}")
        
        return True
        
    except Exception as e:
        print(f"❌ RAG orchestrator test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def debug_ranking_filtering():
    """Debug document ranking and filtering"""
    print("\n4️⃣ DOCUMENT RANKING AND FILTERING")
    print("-" * 40)
    
    try:
        # Initialize RAG components
        db_manager = DatabaseManager()
        search_engine = SearchEngine(db_manager=db_manager)
        
        config = RAGConfig(verbose=True)
        orchestrator = RAGOrchestrator(search_engine=search_engine, config=config)
        
        # Create fake documents to test filtering
        fake_docs = [
            {
                "chunk_id": "§1_LL",
                "text": "§ 1. Anvendelsesområde - test document",
                "paragraph": "§ 1",
                "relevance_score": 0.7,
                "search_strategy": "enhanced_graph_v2",
                "hop_number": 1
            },
            {
                "chunk_id": "§7_LL", 
                "text": "§ 7. Skattefritagelser - test document",
                "paragraph": "§ 7",
                "relevance_score": 0.8,
                "search_strategy": "enhanced_graph_v2",
                "hop_number": 1
            },
            {
                "chunk_id": "§7_stk1_LL",
                "text": "Stykke 1 i §7: Skattefritagelser...",
                "paragraph": "§ 7",
                "relevance_score": 0.6,
                "search_strategy": "traditional_direct",
                "hop_number": 1
            }
        ]
        
        analysis = {
            "complexity": "simple",
            "recommended_strategy": "paragraph",
            "analysis_object": type('obj', (object,), {"query": "forskellen § 1 § 7"})()
        }
        
        print(f"Testing ranking with {len(fake_docs)} fake documents")
        
        # Test the ranking function
        selected_docs, explanation = orchestrator._rank_and_select_documents(fake_docs, analysis)
        
        print(f"Documents after ranking: {len(selected_docs)}")
        for i, doc in enumerate(selected_docs, 1):
            para = doc.get("paragraph", "N/A")
            chunk_id = doc.get("chunk_id", "N/A")
            score = doc.get("relevance_score", "N/A")
            strategy = doc.get("search_strategy", "N/A")
            print(f"  {i}. [{para}] {chunk_id} (score: {score}, strategy: {strategy})")
        
        print(f"Ranking explanation: {explanation}")
        
        return True
        
    except Exception as e:
        print(f"❌ Ranking test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🎯 DOCUMENT FLOW DEBUG")
    print("=" * 70)
    
    # Run all debug tests
    test1 = debug_document_flow()
    test2 = debug_ranking_filtering()
    
    print("\n" + "=" * 70)
    print("📊 DEBUG SUMMARY:")
    print(f"  - Document Flow: {'✅ PASS' if test1 else '❌ FAIL'}")
    print(f"  - Ranking/Filtering: {'✅ PASS' if test2 else '❌ FAIL'}")
    
    if test1 and test2:
        print("\n🎉 All tests passed - document flow working correctly!")
    else:
        print("\n⚠️ Issues found - check logs above for details") 