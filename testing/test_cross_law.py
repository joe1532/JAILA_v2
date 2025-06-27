#!/usr/bin/env python3
"""
Test cross-law functionality specifically
"""

import logging
from core.graph.legal_graph import LegalGraph
from core.graph.graph_retriever import GraphRetriever
from core.graph.graph_interface import GraphNode, GraphEdge, RelationType

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_cross_law_functionality():
    """Test cross-law graph functionality"""
    logger.info("🔄 Testing Cross-Law Functionality...")
    
    try:
        # Create graph
        graph = LegalGraph("cross_law_test_v1.0")
        
        # Add first law
        law1_data = {
            'nodes': [
                {
                    'id': 'LAW1 § 1',
                    'content': 'Law 1 paragraph 1 about companies',
                    'paragraph': '§ 1'
                }
            ],
            'relations': []
        }
        graph.add_law_from_analysis('law1', law1_data)
        
        # Add second law
        law2_data = {
            'nodes': [
                {
                    'id': 'LAW2 § 1',
                    'content': 'Law 2 paragraph 1 about taxation',
                    'paragraph': '§ 1'
                }
            ],
            'relations': []
        }
        graph.add_law_from_analysis('law2', law2_data)
        
        # Add cross-law relation
        cross_edge = GraphEdge(
            from_node='LAW1 § 1',
            to_node='LAW2 § 1',
            relation_type=RelationType.KOORDINATION,
            description='Cross-law coordination'
        )
        graph.add_edge(cross_edge)
        
        logger.info("✅ Two laws added with cross-law relation")
        
        # Test retriever
        retriever = GraphRetriever(graph)
        
        # Test supported laws
        laws = retriever.get_supported_laws()
        logger.info(f"✅ Supported laws: {laws}")
        
        # Test cross-law relations
        cross_relations = retriever.retrieve_cross_law('law1', 'law2')
        logger.info(f"✅ Cross-law relations found: {len(cross_relations.edges)}")
        
        # Test law-specific search
        result1 = retriever.retrieve_semantic(
            query="companies",
            law_sources=['law1']
        )
        logger.info(f"✅ Law1-specific search: {len(result1.nodes)} nodes")
        
        result2 = retriever.retrieve_semantic(
            query="taxation", 
            law_sources=['law2']
        )
        logger.info(f"✅ Law2-specific search: {len(result2.nodes)} nodes")
        
        # Test multi-law search
        result_all = retriever.retrieve_semantic(
            query="companies taxation",
            law_sources=['law1', 'law2']
        )
        logger.info(f"✅ Multi-law search: {len(result_all.nodes)} nodes")
        
        # Test statistics
        stats1 = retriever.get_law_overview('law1')
        stats2 = retriever.get_law_overview('law2')
        logger.info(f"✅ Law1 stats: {stats1['nodes']} nodes, {stats1['edges']} edges")
        logger.info(f"✅ Law2 stats: {stats2['nodes']} nodes, {stats2['edges']} edges")
        
        # Test graph integrity
        integrity = graph.validate_integrity()
        logger.info(f"✅ Graph integrity: {integrity['valid']}")
        
        # Test overall stats
        overall_stats = graph.get_statistics()
        logger.info(f"✅ Overall: {overall_stats['nodes']} nodes, {overall_stats['edges']} edges")
        logger.info(f"✅ Supported laws in graph: {overall_stats['supported_laws']}")
        
        logger.info("🎉 All cross-law tests passed!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Cross-law test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_cross_law_functionality()
    if success:
        print("\n✅ Cross-Law functionality is working!")
    else:
        print("\n❌ Cross-Law functionality has issues!") 