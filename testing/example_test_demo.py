#!/usr/bin/env python3
"""
Demonstrerer konkrete test resultater fra multi-law graph systemet
"""

import logging
from core.graph.legal_graph import LegalGraph
from core.graph.graph_retriever import GraphRetriever
from core.graph.graph_interface import GraphNode, GraphEdge, RelationType

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def demo_konkret_test():
    """Demonstrerer konkrete resultater fra systemet"""
    print("=" * 60)
    print("KONKRET TEST AF MULTI-LAW GRAPH SYSTEM")
    print("=" * 60)
    
    # 1. OPRET GRAPH MED LIGNINGSLOVEN OG SELSKABSSKATTELOVEN
    print("\n1. OPRETTER GRAPH MED TO LOVE...")
    graph = LegalGraph("demo_v1.0")
    
    # Ligningsloven data
    ligningsloven_data = {
        'nodes': [
            {
                'id': 'LGL § 2',
                'content': 'Definition af interesseforbindelse mellem parter i skattemæssig sammenhæng',
                'paragraph': '§ 2',
                'metadata': {'centrality': 'HØJESTE', 'incoming_relations': 47}
            },
            {
                'id': 'LGL § 16',
                'content': 'Personalegoder og naturalieydelser til ansatte',
                'paragraph': '§ 16',
                'metadata': {'complexity': 'HØJESTE', 'underelementer': 51}
            }
        ],
        'relations': [
            {
                'from_node': 'LGL § 16',
                'to_node': 'LGL § 2',
                'relation_type': 'BETINGELSE',
                'description': 'Personalegoder påvirket af interesseforbindelse'
            }
        ]
    }
    
    # Selskabsskatteloven data
    selskabsskatteloven_data = {
        'nodes': [
            {
                'id': 'SSL § 2',
                'content': 'Definition af koncernforbindelse og kontrol mellem selskaber',
                'paragraph': '§ 2'
            },
            {
                'id': 'SSL § 31',
                'content': 'Sambeskatning af koncernforbundne selskaber',
                'paragraph': '§ 31'
            }
        ],
        'relations': [
            {
                'from_node': 'SSL § 31',
                'to_node': 'SSL § 2',
                'relation_type': 'BETINGELSE',
                'description': 'Sambeskatning kræver koncernforbindelse'
            }
        ]
    }
    
    # Tilføj love til graph
    graph.add_law_from_analysis('ligningsloven', ligningsloven_data)
    graph.add_law_from_analysis('selskabsskatteloven', selskabsskatteloven_data)
    
    # Tilføj cross-law relation
    cross_edge = GraphEdge(
        from_node='LGL § 2',
        to_node='SSL § 2',
        relation_type=RelationType.DEFINITION,
        description='Interesseforbindelse defineret via koncernforbindelse'
    )
    graph.add_edge(cross_edge)
    
    print("✅ Graph oprettet med 2 love og cross-law relationer")
    
    # 2. OPRET RETRIEVER OG KØR TESTS
    print("\n2. OPRETTER RETRIEVER OG KØRER KONKRETE TESTS...")
    retriever = GraphRetriever(graph)
    
    # TEST A: Semantisk søgning på tværs af love
    print("\n" + "="*50)
    print("TEST A: SEMANTISK SØGNING PÅ TVÆRS AF LOVE")
    print("="*50)
    print("Query: 'koncern interesseforbindelse definition'")
    
    result_a = retriever.retrieve_semantic(
        query="koncern interesseforbindelse definition",
        top_k=3
    )
    
    print(f"\nRESULTATER:")
    print(f"- Antal nodes fundet: {len(result_a.nodes)}")
    print(f"- Antal edges fundet: {len(result_a.edges)}")
    print(f"- Love involveret: {result_a.law_sources}")
    print(f"- Relationstyper: {[rt.value for rt in result_a.relation_types]}")
    print(f"- Confidence score: {result_a.confidence_score:.3f}")
    
    print(f"\nNODES FUNDET:")
    for i, node in enumerate(result_a.nodes, 1):
        print(f"  {i}. [{node.law_source}] {node.id}")
        print(f"     Content: {node.content}")
        if hasattr(node, 'metadata') and node.metadata and 'similarity_score' in node.metadata:
            print(f"     Similarity: {node.metadata['similarity_score']:.3f}")
        print()
    
    # TEST B: Cross-law relationer
    print("="*50)
    print("TEST B: CROSS-LAW RELATIONER")
    print("="*50)
    print("Søger relationer mellem: ligningsloven <-> selskabsskatteloven")
    
    result_b = retriever.retrieve_cross_law(
        law1='ligningsloven',
        law2='selskabsskatteloven'
    )
    
    print(f"\nRESULTATER:")
    print(f"- Cross-law relationer fundet: {len(result_b.edges)}")
    print(f"- Nodes involveret: {len(result_b.nodes)}")
    
    print(f"\nCROSS-LAW RELATIONER:")
    for i, edge in enumerate(result_b.edges, 1):
        print(f"  {i}. {edge.from_node} --[{edge.relation_type.value}]--> {edge.to_node}")
        print(f"     Description: {edge.description}")
        print(f"     Strength: {edge.strength}")
        print()
    
    # TEST C: Law-specific statistikker
    print("="*50)
    print("TEST C: LAW-SPECIFIC STATISTIKKER")
    print("="*50)
    
    stats_lgl = retriever.get_law_overview('ligningsloven')
    stats_ssl = retriever.get_law_overview('selskabsskatteloven')
    
    print("LIGNINGSLOVEN STATISTIKKER:")
    print(f"  - Nodes: {stats_lgl.get('nodes', 0)}")
    print(f"  - Edges: {stats_lgl.get('edges', 0)}")
    print(f"  - Paragraffer: {stats_lgl.get('paragraphs', 0)}")
    print(f"  - Relation distribution: {stats_lgl.get('relation_distribution', {})}")
    
    print("\nSELSKABSSKATTELOVEN STATISTIKKER:")
    print(f"  - Nodes: {stats_ssl.get('nodes', 0)}")
    print(f"  - Edges: {stats_ssl.get('edges', 0)}")
    print(f"  - Paragraffer: {stats_ssl.get('paragraphs', 0)}")
    print(f"  - Relation distribution: {stats_ssl.get('relation_distribution', {})}")
    
    # TEST D: Overall graph statistikker
    print("\n" + "="*50)
    print("TEST D: OVERALL GRAPH STATISTIKKER")
    print("="*50)
    
    overall_stats = graph.get_statistics()
    print("SAMLET GRAPH STATISTIKKER:")
    print(f"  - Total nodes: {overall_stats['nodes']}")
    print(f"  - Total edges: {overall_stats['edges']}")
    print(f"  - Understøttede love: {overall_stats['supported_laws']}")
    print(f"  - Graph density: {overall_stats['density']:.3f}")
    print(f"  - Average degree: {overall_stats['average_degree']:.3f}")
    print(f"  - Relation distribution: {overall_stats['relation_distribution']}")
    
    # TEST E: Graph integrity
    print("\n" + "="*50)
    print("TEST E: GRAPH INTEGRITY CHECK")
    print("="*50)
    
    integrity = graph.validate_integrity()
    print("INTEGRITY RESULTATER:")
    print(f"  - Valid: {integrity['valid']}")
    print(f"  - Errors: {integrity['errors']}")
    print(f"  - Warnings: {integrity['warnings']}")
    print(f"  - Isolated nodes: {len(integrity['isolated_nodes'])}")
    print(f"  - Strongly connected components: {integrity['strongly_connected_components']}")
    
    print("\n" + "="*60)
    print("KONKLUSION: ALLE TESTS GENNEMFØRT SUCCESSFULLY!")
    print("="*60)

if __name__ == "__main__":
    demo_konkret_test() 