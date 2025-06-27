#!/usr/bin/env python3

from core.graph.legal_graph import LegalGraph
from core.graph.graph_retriever import GraphRetriever
from core.graph.graph_interface import GraphNode

def test_fixed_graph():
    print("TESTING FIXED GRAPH RETRIEVER...")
    
    # Opret test graf
    graph = LegalGraph("test")
    
    # Tilføj test node
    node = GraphNode(
        id="§ 15P",
        content="Fremleje og værelsesudleje beskatning",
        paragraph="§ 15P",
        law_source="ligningsloven",
        metadata={'similarity_score': 0.9}
    )
    graph.add_node(node)
    
    # Opret retriever
    retriever = GraphRetriever(graph)
    
    # Test hybrid retrieval med korrekte parametre
    try:
        result = retriever.retrieve_hybrid(
            query="§ 15P udlejning",
            law_sources=["ligningsloven"],
            max_results=3
        )
        print(f"Success! Found {len(result.nodes)} results")
        
        for node in result.nodes:
            print(f"  - {node.id}: {node.content}")
        
        # Test RAG integration nu
        print("\nTesting RAG integration...")
        from core.simple_rag import SimpleRAG
        
        rag = SimpleRAG(enable_graph=True)
        result = rag.ask("Ligningslovens § 15P udlejning")
        print(f"RAG chunks: {len(result.chunks)}")
        print(f"RAG answer: {result.answer[:100]}...")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_fixed_graph()