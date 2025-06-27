#!/usr/bin/env python3
"""
Multi-Law Graph System Test
Demonstrates graph retrieval across multiple Danish laws
"""

import logging
from typing import Dict, Any

from core.graph.legal_graph import LegalGraph
from core.graph.graph_retriever import GraphRetriever
from core.graph.graph_interface import GraphNode, GraphEdge, RelationType

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def create_sample_multi_law_graph() -> LegalGraph:
    """Create a sample graph with multiple Danish laws"""
    graph = LegalGraph("multi_law_v1.0")
    
    # LIGNINGSLOVEN nodes
    ligningsloven_data = {
        'nodes': [
            {
                'id': 'LGL § 2',
                'content': 'Definition af interesseforbindelse mellem parter',
                'paragraph': '§ 2',
                'metadata': {'centrality': 'HØJESTE', 'incoming_relations': 47}
            },
            {
                'id': 'LGL § 3',
                'content': 'Kursfastsættelse mellem interesseforbundne parter',
                'paragraph': '§ 3'
            },
            {
                'id': 'LGL § 16',
                'content': 'Personalegoder og naturalieydelser',
                'paragraph': '§ 16',
                'metadata': {'complexity': 'HØJESTE', 'underelementer': 51}
            },
            {
                'id': 'LGL § 16, stk. 4',
                'content': 'Firmabiler med miljøtillæg evolution 2021-2025',
                'paragraph': '§ 16',
                'section': 'stk. 4'
            }
        ],
        'relations': [
            {
                'from_node': 'LGL § 3',
                'to_node': 'LGL § 2',
                'relation_type': 'BETINGELSE',
                'description': 'Kursfastsættelse kræver interesseforbindelse'
            },
            {
                'from_node': 'LGL § 16',
                'to_node': 'LGL § 2',
                'relation_type': 'BETINGELSE',
                'description': 'Personalegoder påvirket af interesseforbindelse'
            }
        ]
    }
    
    # SELSKABSSKATTELOVEN nodes
    selskabsskatteloven_data = {
        'nodes': [
            {
                'id': 'SSL § 2',
                'content': 'Definition af koncernforbindelse og kontrol',
                'paragraph': '§ 2'
            },
            {
                'id': 'SSL § 11B',
                'content': 'Tynd kapitalisering - begrænsning af rentefradrag',
                'paragraph': '§ 11B'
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
    
    # PERSONSKATTELOVEN nodes
    personskatteloven_data = {
        'nodes': [
            {
                'id': 'PSL § 20',
                'content': 'Regulering af grundbeløb og satser',
                'paragraph': '§ 20',
                'metadata': {'function': 'CENTRAL_BEREGNING', 'references': 8}
            },
            {
                'id': 'PSL § 3',
                'content': 'Skattepligtig indkomst og fradrag',
                'paragraph': '§ 3'
            }
        ],
        'relations': []
    }
    
    # MOMSLOVEN nodes
    momsloven_data = {
        'nodes': [
            {
                'id': 'ML § 13',
                'content': 'Fritagelser for leverancer og ydelser',
                'paragraph': '§ 13'
            },
            {
                'id': 'ML § 37',
                'content': 'Fradragsret for indgående moms',
                'paragraph': '§ 37'
            }
        ],
        'relations': [
            {
                'from_node': 'ML § 37',
                'to_node': 'ML § 13',
                'relation_type': 'UNDTAGELSE',
                'description': 'Ingen fradrag for fritagne leverancer'
            }
        ]
    }
    
    # Add all laws to graph
    graph.add_law_from_analysis('ligningsloven', ligningsloven_data)
    graph.add_law_from_analysis('selskabsskatteloven', selskabsskatteloven_data)
    graph.add_law_from_analysis('personskatteloven', personskatteloven_data)
    graph.add_law_from_analysis('momsloven', momsloven_data)
    
    # Add cross-law relations
    cross_law_relations = [
        # Ligningsloven -> Selskabsskatteloven
        ('LGL § 2', 'SSL § 2', RelationType.DEFINITION, 'Interesseforbindelse defineret via koncernforbindelse'),
        
        # Ligningsloven -> Personskatteloven
        ('LGL § 16', 'PSL § 20', RelationType.BEREGNING, 'Personalegoder beregnet via grundbeløb'),
        
        # Selskabsskatteloven -> Personskatteloven
        ('SSL § 31', 'PSL § 3', RelationType.KOORDINATION, 'Sambeskatning påvirker personlig indkomst'),
        
        # Ligningsloven -> Momsloven
        ('LGL § 16', 'ML § 37', RelationType.KOORDINATION, 'Personalegoder og momsfradrag koordination')
    ]
    
    for from_node, to_node, rel_type, description in cross_law_relations:
        edge = GraphEdge(
            from_node=from_node,
            to_node=to_node,
            relation_type=rel_type,
            description=description,
            strength=1.0
        )
        graph.add_edge(edge)
    
    return graph


def test_multi_law_retrieval():
    """Test multi-law graph retrieval capabilities"""
    logger.info("🚀 Testing Multi-Law Graph System")
    
    # Create graph
    graph = create_sample_multi_law_graph()
    retriever = GraphRetriever(graph)
    
    # Test 1: Get supported laws
    logger.info("\n📋 Test 1: Supported Laws")
    supported_laws = retriever.get_supported_laws()
    logger.info(f"Supported laws: {supported_laws}")
    
    # Test 2: Law-specific statistics
    logger.info("\n📊 Test 2: Law Statistics")
    for law in supported_laws:
        stats = retriever.get_law_overview(law)
        logger.info(f"{law}: {stats['nodes']} nodes, {stats['edges']} edges")
    
    # Test 3: Semantic search across all laws
    logger.info("\n🔍 Test 3: Semantic Search (All Laws)")
    result = retriever.retrieve_semantic(
        query="interesseforbindelse koncern definition",
        top_k=3
    )
    logger.info(retriever.format_result(result))
    
    # Test 4: Semantic search within specific law
    logger.info("\n🔍 Test 4: Semantic Search (Ligningsloven Only)")
    result = retriever.retrieve_semantic(
        query="personalegoder firmabil",
        top_k=3,
        law_sources=['ligningsloven']
    )
    logger.info(retriever.format_result(result))
    
    # Test 5: Cross-law relations
    logger.info("\n🔀 Test 5: Cross-Law Relations")
    result = retriever.retrieve_cross_law(
        law1='ligningsloven',
        law2='selskabsskatteloven'
    )
    logger.info(retriever.format_result(result))
    
    # Test 6: Relation-based retrieval
    logger.info("\n🔗 Test 6: Relation-Based Retrieval")
    result = retriever.retrieve_by_relation(
        start_node_id='LGL § 2',
        relation_type=RelationType.BETINGELSE,
        depth=2
    )
    logger.info(retriever.format_result(result))
    
    # Test 7: Multi-hop retrieval
    logger.info("\n🔄 Test 7: Multi-Hop Retrieval")
    result = retriever.retrieve_multihop(
        start_node_id='LGL § 16',
        end_node_id='PSL § 20',
        max_hops=2
    )
    logger.info(retriever.format_result(result))
    
    # Test 8: Subgraph extraction
    logger.info("\n🎯 Test 8: Subgraph Extraction")
    result = retriever.retrieve_subgraph(
        center_node_id='LGL § 2',
        radius=2
    )
    logger.info(retriever.format_result(result))
    
    # Test 9: Hybrid retrieval
    logger.info("\n🔄 Test 9: Hybrid Retrieval")
    result = retriever.retrieve_hybrid(
        query="koncern sambeskatning",
        law_sources=['ligningsloven', 'selskabsskatteloven'],
        max_results=5
    )
    logger.info(retriever.format_result(result))
    
    # Test 10: Graph statistics
    logger.info("\n📈 Test 10: Overall Graph Statistics")
    stats = graph.get_statistics()
    logger.info(f"Total nodes: {stats['nodes']}")
    logger.info(f"Total edges: {stats['edges']}")
    logger.info(f"Supported laws: {stats['supported_laws']}")
    logger.info(f"Relation distribution: {stats['relation_distribution']}")
    
    # Test 11: Graph integrity
    logger.info("\n✅ Test 11: Graph Integrity Check")
    integrity = graph.validate_integrity()
    logger.info(f"Valid: {integrity['valid']}")
    if integrity['errors']:
        logger.error(f"Errors: {integrity['errors']}")
    if integrity['warnings']:
        logger.warning(f"Warnings: {integrity['warnings']}")


def demonstrate_legal_scenarios():
    """Demonstrate real legal scenarios using multi-law graph"""
    logger.info("\n🏛️ Legal Scenario Demonstrations")
    
    graph = create_sample_multi_law_graph()
    retriever = GraphRetriever(graph)
    
    # Scenario 1: Corporate tax planning
    logger.info("\n📋 Scenario 1: Corporate Tax Planning")
    logger.info("Query: How do transfer pricing rules interact with thin capitalization?")
    
    result = retriever.retrieve_hybrid(
        query="transfer pricing tynd kapitalisering interesseforbindelse",
        law_sources=['ligningsloven', 'selskabsskatteloven']
    )
    logger.info(retriever.format_result(result))
    
    # Scenario 2: Employee benefits taxation
    logger.info("\n📋 Scenario 2: Employee Benefits Taxation")
    logger.info("Query: How are company cars taxed and what are the calculation rules?")
    
    result = retriever.retrieve_semantic(
        query="firmabil personalegoder beregning satser",
        law_sources=['ligningsloven', 'personskatteloven']
    )
    logger.info(retriever.format_result(result))
    
    # Scenario 3: Cross-law compliance
    logger.info("\n📋 Scenario 3: Cross-Law Compliance")
    logger.info("Query: What are the VAT implications of employee benefits?")
    
    result = retriever.retrieve_cross_law(
        law1='ligningsloven',
        law2='momsloven',
        relation_types=[RelationType.KOORDINATION]
    )
    logger.info(retriever.format_result(result))


def test_law_addition_workflow():
    """Test adding a new law to existing graph"""
    logger.info("\n➕ Testing Law Addition Workflow")
    
    # Start with basic graph
    graph = LegalGraph("expandable_v1.0")
    
    # Add first law
    logger.info("Adding Ligningsloven...")
    ligningsloven_data = {
        'nodes': [
            {
                'id': 'LGL § 1',
                'content': 'Anvendelsesområde for ligningslovens bestemmelser',
                'paragraph': '§ 1'
            }
        ],
        'relations': []
    }
    
    success = graph.add_law_from_analysis('ligningsloven', ligningsloven_data)
    logger.info(f"Ligningsloven added: {success}")
    
    # Add second law with cross-references
    logger.info("Adding Kildeskatteloven...")
    kildeskatteloven_data = {
        'nodes': [
            {
                'id': 'KSL § 1',
                'content': 'Indeholdelse af kildeskat ved udbetaling',
                'paragraph': '§ 1'
            }
        ],
        'relations': [
            {
                'from_node': 'KSL § 1',
                'to_node': 'LGL § 1',
                'relation_type': 'KOORDINATION',
                'description': 'Kildeskat koordineret med ligningsregler'
            }
        ]
    }
    
    success = graph.add_law_from_analysis('kildeskatteloven', kildeskatteloven_data)
    logger.info(f"Kildeskatteloven added: {success}")
    
    # Test retrieval across both laws
    retriever = GraphRetriever(graph)
    result = retriever.retrieve_cross_law('ligningsloven', 'kildeskatteloven')
    logger.info(f"Cross-law relations found: {len(result.edges)}")
    
    # Show final statistics
    stats = graph.get_statistics()
    logger.info(f"Final graph: {stats['nodes']} nodes, {stats['edges']} edges")
    logger.info(f"Laws: {stats['supported_laws']}")


if __name__ == "__main__":
    try:
        # Run all tests
        test_multi_law_retrieval()
        demonstrate_legal_scenarios()
        test_law_addition_workflow()
        
        logger.info("\n✅ All multi-law graph tests completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        raise 